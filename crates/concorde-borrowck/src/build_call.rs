//! Function calls, method calls, call-argument borrow modes, and signature-driven loan flows.

use crate::build::{
    B, BorrowRead, Gave, Op, OpK, SharedCache, SmallU32, VF_REF_ONLY_TOP, VF_SPLIT_FUTURE, VF_SPLIT_FUTURE_ITER,
    VF_SPLIT_ITER, VF_SPLIT_OUT, VF_SUMMARIZED, WellKnown, local_val_in, push_flow, push_flow_same, push_flow_swap,
    set_flag,
};
use crate::ir::*;
use crate::sig::{ALL, INNER, OUT, TOP};
use concorde_check::ast::k;
use concorde_check::cx::Adj;
use concorde_resolve::consts::dk;
use concorde_ty::consts::tk;
use concorde_ty::solve_cpu::tcx::FxMap;

impl B<'_, '_> {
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

    fn eval_args(&mut self, nodes: &[u32]) -> Result<SmallU32, Gave> {
        let mut vs = SmallU32::default();
        for &a in nodes {
            vs.push(self.arg_node(a)?);
        }
        Ok(vs)
    }

    /// The result of call `n` to `def` (None: unknown callee) with input values `inputs`.
    pub(crate) fn finish_call(&mut self, n: u32, ty: u32, def: Option<u32>, inputs: &[u32], extra: Option<u32>) -> u32 {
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
            if !may_flow {
                // `r == NONE` and `n_live == 1`: no loans can flow between values; only `'static` bounds can matter.
                let ed = self.fn_edition(d);
                let static_inputs = self.sigs.get_shared_ref(self.shared, self.cx, d, ed).static_inputs;
                if static_inputs != 0 {
                    for (i, &src) in inputs.iter().enumerate().take(32) {
                        if (static_inputs & (1u32 << i)) != 0 && src != NONE {
                            self.ir.param_vals.push(src);
                        }
                    }
                }
            } else {
                let wk = self.shared.well_known(self.cx);
                let kids = self.kids(n);
                let is_method = self.kind(n) == k::E_METHOD;
                let recv_ty = if is_method && !kids.is_empty() { self.nty(kids[0]) } else { 0 };
                let recv_is_split_val = !inputs.is_empty() && self.has_val_flag(inputs[0], VF_SPLIT_ITER);
                let recv_is_split_future_iter = !inputs.is_empty() && self.has_val_flag(inputs[0], VF_SPLIT_FUTURE_ITER);
                let is_vec_push = is_method && WellKnown::eq(wk.vec_push, d);
                let recv_is_ref_vec = is_vec_push && recv_ty != 0 && self.is_ref_elem_seq_ty(recv_ty);
                let recv_is_split_future_vec =
                    is_vec_push && inputs.len() == 2 && inputs[1] != NONE && self.has_val_flag(inputs[1], VF_SPLIT_FUTURE);
                let is_option_map_ref = is_method && r != NONE && inputs.len() == 2 && inputs[0] == NONE
                    && WellKnown::eq(wk.option_map, d) && self.is_single_ref_wrapper_ty(ty);
                let all_flag = |f: u8| {
                    !inputs.is_empty()
                        && inputs.iter().any(|&v| self.has_val_flag(v, f))
                        && inputs.iter().all(|&v| v == NONE || self.has_val_flag(v, f))
                };
                let (inputs_all_split_future, inputs_all_split_future_iter) =
                    if r != NONE { (all_flag(VF_SPLIT_FUTURE), all_flag(VF_SPLIT_FUTURE_ITER)) } else { (false, false) };
                let is_poll_fn_summarized = r != NONE
                    && inputs.len() == 1
                    && self.has_val_flag(inputs[0], VF_SUMMARIZED)
                    && self.is_fn_mut_future(ty);
                let single_split_fut_ref =
                    (r != NONE && inputs.len() == 1).then(|| self.split_fut_ref_val(inputs[0])).flatten();
                let pin_as_mut_split_fut = (r != NONE && is_method && WellKnown::has(&wk.pin_as_ref, d))
                    .then(|| kids.first().and_then(|&k0| self.local_val_of_path(k0)).and_then(|lv| self.split_fut_ref_val(lv)))
                    .flatten();
                let ed = self.fn_edition(d);
                let sig = self.sigs.get_shared_ref(self.shared, self.cx, d, ed);
                let ret_is_output_only_future = r != NONE
                    && inputs_all_split_future_iter
                    && (sig.is_passthrough || (is_method && inputs.len() == 1 && WellKnown::eq(wk.val_item_consumers[0], d)))
                    && self.shared.future_adt_output_only_assoc(self.cx, ty);
                if r != NONE {
                    let mut flags = (u8::from(sig.self_ref_in_ref_only) * VF_REF_ONLY_TOP)
                        | (u8::from(sig.returns_split_iter) * VF_SPLIT_ITER)
                        | (u8::from(sig.returns_split_out) * VF_SPLIT_OUT);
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
                    set_flag(&mut self.k.val_flags, r, flags);
                    if sig.tuple_inner_only_mask != 0 {
                        self.k.tuple_inner_only_vals.push((r, sig.tuple_inner_only_mask));
                    }
                }
                if sig.static_inputs != 0 {
                    for (i, &src) in inputs.iter().enumerate().take(32) {
                        if (sig.static_inputs & (1u32 << i)) != 0 && src != NONE {
                            self.ir.param_vals.push(src);
                        }
                    }
                }
                // Interior-mutability `&self` write-back (`Cell::{set, replace, swap}`, `RefCell::{replace, swap}`, `OnceCell::set`).
                if inputs.len() >= 2 && inputs[0] != NONE && inputs[1] != NONE {
                    if WellKnown::has(&wk.cell_set_methods, d) {
                        push_flow(&mut self.ir.edges, inputs[1], ALL, inputs[0], INNER);
                    } else if WellKnown::has(&wk.cell_swap_methods, d) {
                        push_flow(&mut self.ir.edges, inputs[1], INNER, inputs[0], INNER);
                        push_flow(&mut self.ir.edges, inputs[0], INNER, inputs[1], INNER);
                    }
                }
                let tb = self.tb;
                let cx = self.cx;
                let shared = self.shared;
                let is_val_consumer = is_method && !recv_is_split_future_iter && WellKnown::has(&wk.val_item_consumers, d);
                let val_consumer_split =
                    is_val_consumer && (recv_is_split_val || (recv_ty != 0 && wk.is_split_iter_adapter(cx, recv_ty)));
                let val_consumer_inner = is_val_consumer
                    && !val_consumer_split
                    && recv_ty != 0
                    && cx.tys.kind(recv_ty) == tk::ADT
                    && shared.iter_adt_inner_only(cx, cx.tys.ent(recv_ty)[1]);
                let arg_node = |idx: u8| -> Option<u32> {
                    if is_method && idx == 0 { kids.first().copied() } else { kids.get(1 + idx as usize).copied() }
                };
                let local_val = |node: u32| local_val_in(tb, &self.k.local_of, &self.ir.locals, node);
                let ref_target = |an: u32| -> Option<u32> {
                    (tb.body.kind[an as usize] == k::E_REF && tb.body.flags[an as usize] & k::F_REF_RAW == 0)
                        .then(|| tb.body.kid_list(an).first().copied())
                        .flatten()
                };
                let summary_of = |an: u32| -> Option<(usize, &crate::build::ClosureSummary)> {
                    (tb.body.kind[an as usize] == k::E_CLOSURE)
                        .then(|| self.k.closures.get(&an).and_then(|&ci| self.k.closure_summaries.get(ci).filter(|s| s.known).map(|s| (ci, s))))
                        .flatten()
                };
                if is_method
                    && r != NONE
                    && !inputs.is_empty()
                    && WellKnown::eq(wk.future_poll, d)
                    && let Some(&(_, orig_fut)) = self.k.split_fut_refs.iter().find(|&&(x, _)| x == inputs[0])
                {
                    push_flow(&mut self.ir.edges, orig_fut, TOP, r, ALL);
                } else if is_option_map_ref
                    && let Some(&cb_arg) = kids.get(2)
                    && let Some((ci, sum)) = summary_of(cb_arg)
                    && sum.param_mask == 0
                    && !sum.item_cap_mask.is_empty()
                    && !sum.ret_inner_cap_mask.is_empty()
                {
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
                    && let Some(lv) = local_val(k0)
                {
                    push_flow_same(&mut self.ir.edges, inputs[1], lv);
                    if recv_is_split_future_vec {
                        set_flag(&mut self.k.val_flags, lv, VF_SPLIT_FUTURE_ITER);
                    }
                } else if is_method
                    && recv_is_split_future_iter
                    && r != NONE
                    && inputs.len() == 1
                    && WellKnown::eq(wk.val_item_consumers[0], d)
                    && (ret_is_output_only_future
                        || (cx.tys.ok(ty)
                            && cx.tys.ent(ty)[0] == tk::ADT
                            && (WellKnown::eq(wk.vec_adt, cx.tys.ent(ty)[1]) || cx.tys.ent(ty)[1] == cx.tys.boxed)))
                {
                    push_flow_same(&mut self.ir.edges, inputs[0], r);
                    set_flag(
                        &mut self.k.val_flags,
                        r,
                        if ret_is_output_only_future { VF_SPLIT_FUTURE } else { VF_SPLIT_FUTURE_ITER },
                    );
                } else if r != NONE && inputs.len() == 1 && wk.is_deref_item_iter(cx, ty) {
                    if inputs[0] != NONE {
                        if recv_is_split_val || (recv_ty != 0 && wk.is_split_iter_adapter(cx, recv_ty)) {
                            push_flow_same(&mut self.ir.edges, inputs[0], r);
                        } else {
                            push_flow_swap(&mut self.ir.edges, inputs[0], r);
                        }
                    }
                } else if r != NONE
                    && inputs.len() == 2
                    && let Some((inner_iter_ty, is_map)) = wk.split_iter_inner(cx, ty)
                {
                    let (param_mask, cb_ret_split_future) = if is_map
                        && let Some(&cb_arg) = kids.get(2)
                        && let Some((_, sum)) = summary_of(cb_arg)
                    {
                        if sum.ret_split_future { (sum.item_param_mask, true) } else { (sum.param_mask, false) }
                    } else {
                        (7u8, false)
                    };
                    let out_split_future_iter = cb_ret_split_future || (!is_map && recv_is_split_future_iter);
                    let edges = &mut self.ir.edges;
                    if inputs[0] != NONE {
                        if param_mask == 0 {
                            push_flow(edges, inputs[0], ALL, r, INNER);
                        } else if (!is_map && recv_is_split_future_iter)
                            || (!recv_is_split_future_iter
                                && (wk.is_split_iter_adapter(cx, inner_iter_ty) || recv_is_split_val))
                            || (cb_ret_split_future && recv_is_split_future_iter)
                        {
                            push_flow_same(edges, inputs[0], r);
                        } else if !recv_is_split_future_iter
                            && (cx.tys.kind(inner_iter_ty) == tk::REF_MUT
                                || ((param_mask & (1 | 2)) == 0
                                    && recv_ty != 0
                                    && shared.is_multi_region_adt_cached(cx, recv_ty, self.carry_memo)))
                        {
                            push_flow_swap(edges, inputs[0], r);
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
                        set_flag(&mut self.k.val_flags, r, VF_SPLIT_FUTURE_ITER);
                    }
                } else {
                    let orig_self_split_val = if sig.self_adt_split_out && is_method && r != NONE && !inputs.is_empty() {
                        self.k
                            .temp_ref_vals
                            .iter()
                            .find(|&&(x, _)| x == inputs[0])
                            .map(|&(_, tv)| tv)
                            .or_else(|| {
                                (recv_ty != 0 && shared.is_multi_region_adt_cached(cx, recv_ty, self.carry_memo))
                                    .then(|| kids.first().copied().and_then(local_val).filter(|&lv| lv != NONE))
                                    .flatten()
                            })
                    } else {
                        None
                    };
                    let cb_param_mask: Option<u8> = if sig.cb_arg_flows != 0 && sig.cb_out_inputs != 0 {
                        let (mut mask, mut any_cb, mut ok) = (0u8, false, true);
                        for idx in (0..inputs.len().min(32)).filter(|&i| (sig.cb_out_inputs & (1u32 << i)) != 0) {
                            any_cb = true;
                            match arg_node(idx as u8).and_then(summary_of) {
                                Some((_, s)) => mask |= s.param_mask,
                                None => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        (any_cb && ok).then_some(mask)
                    } else {
                        None
                    };
                    let mut callee_args: Option<&[u32]> = None;
                    for (fi, (&[i, sb, dst, db], cond)) in sig.flows.iter().zip(&sig.conds).enumerate() {
                        let mut sb = sb;
                        if fi < 64
                            && (sig.cb_arg_flows & (1u64 << fi)) != 0
                            && let Some(pm) = cb_param_mask
                        {
                            if pm == 0 {
                                continue;
                            }
                            if pm & (1 | 2) == 0 {
                                if sb == TOP {
                                    continue;
                                }
                                if sb == ALL {
                                    sb = INNER;
                                }
                            }
                        }
                        let Some(&src) = inputs.get(i as usize) else { continue };
                        let target = if dst == OUT { r } else { inputs.get(dst as usize).copied().unwrap_or(NONE) };
                        if src == NONE || target == NONE {
                            continue;
                        }
                        if !cond.is_empty() {
                            let args = *callee_args.get_or_insert_with(|| {
                                tb.callee
                                    .get(&n)
                                    .or_else(|| kids.first().and_then(|c| tb.callee.get(c)))
                                    .map_or(&[], |a| a.1.as_slice())
                            });
                            if !args.is_empty()
                                && !cond.iter().any(|&p| param_carries_with(cx, shared, self.carry_memo, d, p, args))
                            {
                                continue;
                            }
                        }
                        // Passing `&f`/`&mut f` of a summarized closure local to an `impl Fn*` (`cb_out`) parameter:
                        // the closure's return loans sit in `f.TOP`, not in the `&mut f` borrow loan (`src.TOP`).
                        let mut flow_src = src;
                        if sb == TOP
                            && (i as usize) < 32
                            && (sig.cb_out_inputs & (1u32 << i)) != 0
                            && let Some(target_node) = arg_node(i).and_then(ref_target)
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
                            if db == TOP || db == INNER {
                                push_flow(&mut self.ir.edges, ov, db, r, db);
                            } else {
                                push_flow(&mut self.ir.edges, flow_src, flow_sb, target, db);
                            }
                            continue;
                        }
                        if dst != OUT && db == TOP {
                            let local_node = arg_node(dst).and_then(|an| ref_target(an).or((is_method && dst == 0).then_some(an)));
                            if let Some(ln) = local_node
                                && let Some(lv) = local_val(ln)
                                && lv != NONE
                                && let lty = tb.ty.get(ln as usize).copied().unwrap_or(0)
                                && shared.is_multi_region_adt_cached(cx, lty, self.carry_memo)
                            {
                                push_flow(&mut self.ir.edges, flow_src, flow_sb, lv, TOP);
                            } else {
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
        if self.cx.tys.kind(ty) == tk::NEVER || def.is_some_and(|d| self.returns_never(d)) {
            self.unreachable();
        }
        r
    }

    /// Whether `t` is unsized: `str`, a slice, a trait object, or a struct whose last field is one of them.
    fn is_unsized(&self, t: u32) -> bool {
        let e = self.cx.tys.ent(t);
        matches!(e[0], tk::STR | tk::SLICE | tk::DYN)
            || (e[0] == tk::ADT
                && self.cx.w.kind(e[1]) == dk::STRUCT
                && self
                    .cx
                    .f
                    .fields
                    .get(&e[1])
                    .and_then(|f| f.last())
                    .and_then(|&f| self.cx.w.ty_of.get(f as usize))
                    .is_some_and(|&ft| matches!(self.cx.tys.kind(ft), tk::STR | tk::SLICE | tk::DYN)))
    }

    /// Whether fn `d`'s signature returns `!`.
    fn returns_never(&self, d: u32) -> bool {
        let sig = self.cx.w.ty_of.get(d as usize).copied().unwrap_or(0);
        let e = self.cx.tys.ent(sig);
        e[0] == tk::FN_PTR && self.cx.tys.list(e[1]).last().is_some_and(|&o| self.cx.tys.kind(o) == tk::NEVER)
    }

    pub(crate) fn call(&mut self, n: u32, ty: u32) -> Result<Op, Gave> {
        let kids = self.kids(n);
        let callee = kids[0];
        let (callee_def, ctor) = self.call_callee(n, callee, true);
        if ctor {
            let mut vs = SmallU32::default();
            for &a in &kids[1..] {
                vs.push(self.val_node(a)?);
            }
            if let Some(adt) = self.adt_def(ty)
                && self.sigs.struct_field_buckets(self.shared, self.cx, adt).is_some_and(|b| b.len() == vs.len())
            {
                let r = self.val_for(ty);
                self.def_val(r, n);
                for (i, &v) in vs.iter().enumerate() {
                    let mask = self.sigs.struct_fields[&adt].as_deref().unwrap()[i];
                    self.use_val(v, n);
                    self.flow_struct_field(v, r, mask);
                }
                return Ok(Op::val(r, ty));
            }
            let merge = self.is_multi_region_adt(ty);
            return Ok(self.fold_vals(vs.as_slice(), ty, n, merge));
        }
        if callee_def.is_some() {
            let vs = self.eval_args(&kids[1..])?;
            return Ok(Op::val(self.finish_call(n, ty, callee_def, vs.as_slice(), None), ty));
        }
        // Call of a value: closure by its kind, else value itself (fn pointer, `&dyn Fn`, parameter).
        let c = self.adj(callee)?;
        let e = self.cx.tys.ent(c.ty);
        let through = self.tb.callee.get(&n).and_then(|c| self.cx.fn_calls.iter().position(|&d| d == c.0)).map(|i| i % 3);
        let kind = match through {
            Some(k) => Some(k as u32),
            None if e[0] == tk::CLOSURE => {
                let args = self.cx.tys.list(e[2]);
                Some(args.len().checked_sub(3).map_or(2, |i| args[i].wrapping_sub(concorde_ty::consts::ty::INT0)))
            }
            None => None,
        };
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
        let vs = self.eval_args(&kids[1..])?;
        Ok(Op::val(self.finish_call(n, ty, None, vs.as_slice(), Some(cv)), ty))
    }

    pub(crate) fn method(&mut self, n: u32, ty: u32) -> Result<Op, Gave> {
        let kids = self.kids(n);
        let recv = self.adj(kids[0])?;
        let by_ref = match (&recv.k, self.tb.callee.get(&n)) {
            (OpK::P(_), Some((d, args))) => {
                let sr = self.shared.self_ref_cached(self.cx, *d);
                let in_trait = self.cx.w.kind(self.cx.w.parent(*d)) == dk::TRAIT;
                let self_arg = if in_trait { args.first().map_or(0, |&a| self.cx.tys.kind(a)) } else { 0 };
                let recv_ref = matches!(self.cx.tys.kind(recv.ty), tk::REF | tk::REF_MUT);
                match (sr, self_arg) {
                    (1, _) => Some(false),
                    (2, _) => Some(true),
                    (0, tk::REF) if !recv_ref => Some(false),
                    (0, tk::REF_MUT) if !recv_ref => Some(true),
                    (0, _) if self.is_pin_mut(recv.ty) && crate::sig::pin_shared_self_of(self.cx.ar, self.cx.w, *d) => {
                        Some(false)
                    }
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
        Ok(Op::val(self.finish_call(n, ty, self.tb.callee.get(&n).map(|c| c.0), vs.as_slice(), None), ty))
    }

    /// A call argument: a `&mut` place passed on is reborrowed (`&mut *x`), not moved.
    pub fn arg_node(&mut self, a: u32) -> Result<u32, Gave> {
        let o = self.adj(a)?;
        if matches!(o.k, OpK::P(_)) && self.cx.tys.kind(o.ty) == tk::REF_MUT {
            let d = self.deref_builtin(o, a);
            let call = self.receiver_of(a);
            return Ok(self.borrow(d, true, call, a, false));
        }
        Ok(self.consume(o, a))
    }

    /// Chooses `BorrowRead` for the `&self`/`&mut self` receiver of `call_node`.
    pub(crate) fn method_borrow_read(&mut self, call_node: u32, recv_ty: u32, recv_val: u32, mutable: bool) -> BorrowRead {
        if self.kind(call_node) != k::E_METHOD {
            return BorrowRead::All;
        }
        let Some(&(d, _)) = self.tb.callee.get(&call_node) else { return BorrowRead::All };
        let ret_carries = self.carries(self.nty(call_node));
        let is_split_val = self.has_val_flag(recv_val, VF_SPLIT_ITER);
        let ed = self.fn_edition(d);
        let sig = self.sigs.get_shared_ref(self.shared, self.cx, d, ed);
        if mutable && sig.known && !sig.flows.iter().any(|&[src, _, dst, _]| src == 0 && (dst != OUT || ret_carries)) {
            return BorrowRead::WriteOnly;
        }
        let (self_adt_inner, self_adt_top, ret_self_assoc_sym) =
            (sig.self_adt_inner_only, sig.self_adt_top_only, sig.ret_self_assoc_sym);
        let wk = self.shared.well_known(self.cx);
        if WellKnown::has(&wk.pin_as_ref, d)
            && self.adt_def(recv_ty).is_some()
            && let Some(&p_ty) = self.cx.tys.list(self.cx.tys.ent(recv_ty)[2]).first()
            && self.cx.tys.ok(p_ty)
        {
            let pe = self.cx.tys.ent(p_ty);
            if matches!(pe[0], tk::REF | tk::REF_MUT)
                || (pe[0] == tk::ADT && self.shared.deref_adt_inner_only(self.cx, pe[1]))
            {
                return BorrowRead::InnerOnly;
            }
        }
        if WellKnown::has(&wk.slice_concat, d) && self.is_ref_elem_seq_ty(recv_ty) {
            return BorrowRead::InnerOnly;
        }
        if let Some(asym) = ret_self_assoc_sym
            && self.has_val_flag(recv_val, VF_SPLIT_OUT)
            && self.shared.assoc_ty_param_drops_refs(self.cx, recv_ty, asym)
        {
            return BorrowRead::InnerOnly;
        }
        if WellKnown::has(&wk.vec_as_slice, d)
            && self.is_ref_elem_seq_ty(recv_ty)
            && self.call_arg_is_adt_inner_only(call_node)
        {
            return BorrowRead::InnerOnly;
        }
        if WellKnown::has(&wk.mut_item_consumers, d) {
            if !self.has_val_flag(recv_val, VF_SPLIT_FUTURE_ITER)
                && (is_split_val || wk.is_split_iter_adapter(self.cx, recv_ty))
            {
                return BorrowRead::TopOnly;
            }
            if let Some(adt) = self.adt_def(recv_ty) && self.shared.iter_adt_inner_only(self.cx, adt) {
                return BorrowRead::InnerOnly;
            }
        }
        if (self_adt_inner || self_adt_top) && (self.is_multi_region_adt(recv_ty) || self.is_single_ref_wrapper_ty(recv_ty)) {
            return if self_adt_inner { BorrowRead::InnerOnly } else { BorrowRead::TopOnly };
        }
        BorrowRead::All
    }

    /// True if call/method expression `n` is passed directly as an argument whose callee's `arg_adt_inner_only` is set.
    pub(crate) fn call_arg_is_adt_inner_only(&mut self, n: u32) -> bool {
        let Some((_, d, arg_idx)) = self.parent_call_arg(n) else { return false };
        let ed = self.fn_edition(d);
        let sig = self.sigs.get_shared_ref(self.shared, self.cx, d, ed);
        sig.known && (sig.arg_adt_inner_only & (1u32 << arg_idx)) != 0
    }

    /// Chooses `BorrowRead` for an explicit `&expr` / `&mut expr` node `n` passed as a call/method argument.
    pub(crate) fn ref_arg_borrow_read(&mut self, n: u32, pointee_ty: u32, mutable: bool) -> BorrowRead {
        let is_ref_seq = self.is_ref_elem_seq_ty(pointee_ty);
        if self.has_adj(n)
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
            if !sig.flows.iter().any(|&[src, _, dst, _]| src as usize == arg_idx && (dst != OUT || ret_carries)) {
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
                return cx
                    .f
                    .param_index
                    .get(&pd)
                    .and_then(|&i| args.get(i as usize))
                    .is_none_or(|&t| shared.carries_fast(cx, t, carry_memo));
            }
        }
    }
    true
}
