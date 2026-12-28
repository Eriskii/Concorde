//! Closure and `async`/`gen` block checking, capture flow summaries, and capture place construction.

use crate::build::{B, BorrowRead, Gave, Op, UNION_FIELD, VF_SPLIT_FUTURE, VF_SUMMARIZED};
use crate::ir::*;
use crate::sig::{ALL, INNER, TOP};
use concorde_check::ast::k;
use concorde_check::capture_place::{IMM, MUT, PK, UNIQUE, VALUE};
use concorde_resolve::consts::dk;
use concorde_ty::consts::tk;

/// Summary of which captures/parameters of a closure body flow into its `ret_val`.
/// Bits per capture/param: `1` = own borrow, `2` = `TOP`, `4` = `INNER`.
#[derive(Clone, Default)]
pub struct ClosureSummary {
    pub cap_mask: Vec<u8>,
    pub item_cap_mask: Vec<u8>,
    pub ret_inner_cap_mask: Vec<u8>,
    pub param_mask: u8,
    pub item_param_mask: u8,
    /// For capture-free closures returning a tuple `(e0, e1, ...)`: bit `k` is set iff element `k` does not
    /// depend on any parameter's own loan or `TOP` slot (only `INNER` or region-free), while another element does.
    pub ret_tuple_inner_only_mask: u8,
    pub ret_split_future: bool,
    pub known: bool,
}

/// Computes which captures and parameters of closure `ci` can flow into its `ret_val` via reverse-BFS over `ir.edges`.
pub(crate) fn summarize_closure(b: &B<'_, '_>, ci: usize) -> ClosureSummary {
    let cl = &b.tb.closures[ci];
    let n_caps = cl.caps.len();
    let rv = b.ir.ret_val;
    let n_slots = (b.ir.n_vals as usize) * 2;
    if rv == NONE || n_slots == 0 {
        return ClosureSummary { cap_mask: vec![0; n_caps], known: true, ..ClosureSummary::default() };
    }
    let (mut rev_off, mut rev_data, mut stack) = (vec![], vec![], Vec::with_capacity(16));
    crate::check::build_csr(n_slots, &mut rev_off, &mut rev_data, &mut stack, |push| {
        for &(from, to) in b.ir.edges.iter().chain(&b.k.summary_edges) {
            if (from as usize) < n_slots && (to as usize) < n_slots {
                push(to as usize, from);
            }
        }
    });
    let mut reach = vec![false; n_slots];
    let mut local_loan_reaches = vec![false; b.ir.locals.len()];
    let mut param_own_loan_reaches = vec![false; b.ir.locals.len()];
    let mut run_bfs = |seeds: &[u32], reach: &mut [bool], local_loan: &mut [bool], mut param_own: Option<&mut [bool]>| {
        reach.fill(false);
        stack.clear();
        for &s in seeds {
            if (s as usize) < n_slots && !reach[s as usize] {
                reach[s as usize] = true;
                stack.push(s);
            }
        }
        while let Some(s) = stack.pop() {
            for &pred in &rev_data[rev_off[s as usize] as usize..rev_off[s as usize + 1] as usize] {
                if !reach[pred as usize] {
                    reach[pred as usize] = true;
                    stack.push(pred);
                }
            }
        }
        local_loan.fill(false);
        if let Some(po) = param_own.as_deref_mut() {
            po.fill(false);
        }
        for l in &b.ir.loans {
            if (l.slot as usize) < n_slots
                && reach[l.slot as usize]
                && let place = &b.ir.places[l.place as usize]
                && let Root::Local(loc) = place.root
                && (loc as usize) < local_loan.len()
            {
                local_loan[loc as usize] = true;
                if let Some(po) = param_own.as_deref_mut()
                    && !matches!(place.projs.first(), Some(Proj::Deref(Ptr::Shared)))
                {
                    po[loc as usize] = true;
                }
            }
        }
    };
    let slot_mask = |reach: &[bool], own: bool, val: u32| -> u8 {
        let mut m = u8::from(own);
        if val != NONE {
            let (t, i) = (Ir::slot(val, TOP) as usize, Ir::slot(val, INNER) as usize);
            m |= u8::from(t < n_slots && reach[t]) << 1;
            m |= u8::from(i < n_slots && reach[i]) << 2;
        }
        m
    };
    let collect_caps = |reach: &[bool], local_loan: &[bool]| -> Vec<u8> {
        if n_caps == 0 {
            return vec![];
        }
        cl.caps
            .iter()
            .map(|cap| {
                let li = b.k.local_of.get(b.alias_root(cap.var) as usize).copied().unwrap_or(NONE);
                b.ir.locals.get(li as usize).map_or(0, |loc| slot_mask(reach, local_loan[li as usize], loc.val))
            })
            .collect()
    };
    let collect_params = |reach: &[bool], param_own: &[bool]| -> u8 {
        b.ir.locals
            .iter()
            .enumerate()
            .filter(|(_, loc)| loc.param)
            .fold(0u8, |pm, (li, loc)| pm | slot_mask(reach, param_own[li], loc.val))
    };
    run_bfs(&[Ir::slot(rv, TOP), Ir::slot(rv, INNER)], &mut reach, &mut local_loan_reaches, Some(&mut param_own_loan_reaches));
    let param_mask = collect_params(&reach, &param_own_loan_reaches);
    let cap_mask = collect_caps(&reach, &local_loan_reaches);
    let ret_is_ref = matches!(b.cx.tys.kind(cl.ret), tk::REF | tk::REF_MUT);
    let ret_split_future = b.ret_split_future_state == 1;
    let need_top_bfs = ret_split_future
        || (n_caps > 0
            && (ret_is_ref
                || (b.shared.well_known(b.cx).is_split_iter_adapter(b.cx, cl.ret) && !b.ret_has_split_future_iter)));
    let (item_cap_mask, item_param_mask) = if need_top_bfs {
        run_bfs(&[Ir::slot(rv, TOP)], &mut reach, &mut local_loan_reaches, ret_split_future.then_some(&mut param_own_loan_reaches));
        let ipm = if ret_split_future { collect_params(&reach, &param_own_loan_reaches) } else { param_mask };
        (collect_caps(&reach, &local_loan_reaches), ipm)
    } else {
        (vec![], param_mask)
    };
    let ret_inner_cap_mask = if n_caps > 0 && ret_is_ref {
        run_bfs(&[Ir::slot(rv, INNER)], &mut reach, &mut local_loan_reaches, None);
        collect_caps(&reach, &local_loan_reaches)
    } else {
        vec![]
    };
    let mut ret_tuple_inner_only_mask = 0u8;
    if n_caps == 0
        && b.ret_tuple_state == 1
        && (param_mask & (1 | 2)) != 0
        && let Some((elems, n)) = b.ret_tuple_vals
    {
        for (k, &ev) in elems[..n as usize].iter().enumerate() {
            if ev == NONE {
                ret_tuple_inner_only_mask |= 1u8 << k;
            } else {
                run_bfs(&[Ir::slot(ev, TOP), Ir::slot(ev, INNER)], &mut reach, &mut local_loan_reaches, Some(&mut param_own_loan_reaches));
                if collect_params(&reach, &param_own_loan_reaches) & (1 | 2) == 0 {
                    ret_tuple_inner_only_mask |= 1u8 << k;
                }
            }
        }
    }
    ClosureSummary {
        cap_mask,
        item_cap_mask,
        ret_inner_cap_mask,
        param_mask,
        item_param_mask,
        ret_tuple_inner_only_mask,
        ret_split_future,
        known: true,
    }
}

impl B<'_, '_> {
    /// Walks the body of closure or `async`/`gen` block `ci` as its own CFG, initializing captured upvars and
    /// closure parameters at entry so borrowck catches use-after-move, aliasing, and dangling-ref errors inside.
    pub(crate) fn closure_body(&mut self, ci: usize) -> Result<(), Gave> {
        let cl = &self.tb.closures[ci];
        let (node, ret_ty) = (cl.node, cl.ret);
        if node as usize >= self.tb.body.len() {
            return Err("bad closure node");
        }
        self.is_fn_body = true;
        self.init_entry(ret_ty);
        // By-value captures are owned by the closure (declared in scope 0 so returning a ref to them is `E0515`,
        // except for `async` closures whose returned lending `CallRefFuture<'_>` may borrow `self`'s captures);
        // borrow captures live in the outer frame (initialized at entry, not killed at closure exit).
        let is_async_closure = self.kind(node) == k::E_CLOSURE && self.fl(node) & k::F_ASYNC != 0;
        let is_move_closure = self.kind(node) == k::E_CLOSURE && self.fl(node) & k::F_MOVE != 0;
        let mut cap_roots: Vec<(u32, bool)> = Vec::new();
        for cap in &self.tb.closures[ci].caps {
            let root = self.alias_root(cap.var);
            if root as usize >= self.tb.body.len() {
                continue;
            }
            let by_val = cap.kind == VALUE;
            if let Some(entry) = cap_roots.iter_mut().find(|(r, _)| *r == root) {
                entry.1 &= by_val;
            } else {
                cap_roots.push((root, by_val));
            }
        }
        for (root, all_by_val) in cap_roots {
            let l = self.local(root);
            let v = self.ir.locals[l as usize].val;
            let lty = self.ir.locals[l as usize].ty;
            if v != NONE {
                self.ir.param_vals.push(v);
                // Prior sibling closure / `async` block summaries are already computed: preserve `VF_SUMMARIZED`
                // (return/capture split) or `VF_SPLIT_FUTURE` when captured by a later nested closure/`async` block.
                let p = self.tb.body.parent[root as usize];
                if p != concorde_check::ast::NONE
                    && self.kind(p) == k::STMT_LET
                    && let Some(&init) = self.kids(p).last()
                    && init != root
                    && matches!(self.kind(init), k::E_CLOSURE | k::E_BLOCK)
                    && let Some(&ici) = self.k.closures.get(&init)
                    && self.k.closure_summaries.get(ici).is_some_and(|s| s.known)
                {
                    if self.kind(init) == k::E_CLOSURE && self.cx.tys.kind(lty) == tk::CLOSURE {
                        self.set_val_flag(v, VF_SUMMARIZED);
                        self.k.val_closures.push((v, ici));
                    } else if self.kind(init) == k::E_BLOCK && self.fl(init) & k::F_ASYNC != 0 {
                        self.set_val_flag(v, VF_SPLIT_FUTURE);
                    }
                }
            }
            if all_by_val && !is_async_closure && (is_move_closure || !self.is_copy(lty)) {
                self.declare(l);
            }
            let path = self.ir.locals[l as usize].path;
            self.pt(op::INIT, path, 0, node);
        }
        let (v, tail_node) = match self.kind(node) {
            k::E_BLOCK => {
                let o = self.block_body(node, ret_ty)?;
                (self.consume(o, node), node)
            }
            k::E_CLOSURE => {
                let double_ref_top = {
                    let p = self.tb.body.parent[node as usize];
                    let wk = self.shared.well_known(self.cx);
                    p != concorde_check::ast::NONE
                        && self.kind(p) == k::E_METHOD
                        && self
                            .tb
                            .callee
                            .get(&p)
                            .is_some_and(|&(d, _)| {
                                crate::build::WellKnown::eq(wk.option_map, d)
                                    || crate::build::WellKnown::eq(wk.option_and_then, d)
                            })
                        && self.kids(p).get(2) == Some(&node)
                        && self.kids(p).first().is_some_and(|&recv| {
                            self.kind(recv) == k::E_METHOD
                                && self
                                    .tb
                                    .callee
                                    .get(&recv)
                                    .is_some_and(|&(d, _)| crate::build::WellKnown::eq(wk.option_as_ref, d))
                        })
                };
                let kids = self.kids(node);
                let mut pi = 0usize;
                let mut body_expr = None;
                for &c in &kids {
                    match self.kind(c) {
                        k::PARAM => {
                            let fallback = self.tb.closures[ci].params.get(pi).copied().unwrap_or(0);
                            self.param_with(c, fallback, double_ref_top && pi == 0)?;
                            pi += 1;
                        }
                        kd if (k::TY_PATH..=k::TY_TYPEOF).contains(&kd) => {}
                        _ => body_expr = Some(c),
                    }
                }
                let Some(e) = body_expr else { return Err("no closure body") };
                (self.val_node(e)?, e)
            }
            kd => return Err(k::kind_name(kd)),
        };
        self.finish_body(v, tail_node, node);
        Ok(())
    }

    /// A closure (or async block) `n`: its captures are borrowed or moved here; the closure holds what they hold.
    pub fn closure(&mut self, n: u32, ty: u32) -> Result<Op, Gave> {
        let r = self.val_for(ty);
        self.def_val(r, n);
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
                let wk = self.shared.well_known(self.cx);
                p != concorde_check::ast::NONE
                    && matches!(self.kind(p), k::E_METHOD | k::E_CALL)
                    && self.kids(p).get(2) == Some(&n)
                    && (wk.is_flat_map_ty(self.cx, self.nty(p))
                        || (ret_split_fut && wk.split_iter_inner(self.cx, self.nty(p)).is_some_and(|(_, is_map)| is_map)))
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
                // `r.INNER` holds ALL captures; `r.TOP` holds ONLY what flows into the return value (or `FlatMap::Item`).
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
                self.k.val_closures.push((r, ci));
            }
        } else if is_async_block && has_summary {
            self.set_val_flag(r, VF_SPLIT_FUTURE);
        }
        Ok(Op::val(r, ty))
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
            if self.cx.tys.kind(t) == tk::PARAM {
                t = args.get(self.cx.tys.ent(t)[1] as usize).copied().unwrap_or(0);
            }
            match *x {
                PK::Deref => {
                    p = p.with(Proj::Deref(self.ptr_of(t)?));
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
                            self.cx
                                .f
                                .fields
                                .get(&owner)
                                .and_then(|v| v.get(i as usize))
                                .and_then(|&f| self.cx.w.ty_of.get(f as usize).copied())
                                .unwrap_or(0)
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
