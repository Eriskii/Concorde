//! `recv.name::<..>(args)`: probe once the receiver's head is known, then instantiate the method.

use crate::ast::k;
use crate::cx::{Callee, Chk, pk};
use crate::fire::Fire;
use concorde_ty::consts::tk;
use concorde_ty::print::Printer;

impl Chk<'_> {
    pub fn fire_method(&mut self, i: usize) -> Fire {
        let p = self.pend[i];
        let bi = p.body as usize;
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        let g = p.node;
        let kids = b.kid_list(g - base);
        let (recv, seg, args) = (kids[0], kids[1], &kids[2..]);
        let rt = self.ty[(base + recv) as usize];
        let rs = self.shallow(rt);
        if self.is_infer(rs) && self.phase == 0 {
            return Fire::Wait;
        }
        let rr = if self.s.tcx.arg_flags(rs) & concorde_ty::consts::tf::HAS_INFER == 0 {
            rs
        } else {
            self.resolve(rt)
        };
        let fp = Self::hash_resolved(&[rr]);
        if self.pend[i].seen == fp && self.phase == 0 {
            return Fire::Wait;
        }
        // `&_`: the autoderef chain ends in an unknown type (a projection still to normalize): decide later. The
        // probe takes the chain from here (it would make the same one again).
        let mut steps = None;
        if self.phase == 0 {
            let (s, stuck) = self.autoderef(bi, rr);
            if stuck {
                return Fire::Wait;
            }
            steps = Some(s);
        }
        let name = b.payload[seg as usize];
        let Some(mut pick) = self.probe(bi, g, rr, name, steps) else {
            self.pend[i].seen = fp;
            if self.phase >= 2 {
                if self.is_infer(rs) && self.drain_own_resolves(rt) {
                    return Fire::Wait;
                }
                let rs = self.resolve(rt);
                if self.is_infer(rs)
                    && self.has_live_pend(p.body, |_, j, q| j != i && q.node == base + recv)
                {
                    return Fire::Wait;
                }
                let out_ty = self.ty[g as usize];
                self.unify(out_ty, concorde_ty::consts::ty::ERROR);
                if self.kind(rs) != tk::ERROR {
                    let names = Printer::new(self.s.tcx.view(), self.f);
                    let mname = self.f.syms.get(name as usize).map_or("", String::as_str);
                    let msg = format!("no method named `{mname}` found for type `{}`", names.ty(rs));
                    self.user_err(bi, crate::errors::ek::NO_METHOD, g, msg);
                }
                return Fire::Done;
            }
            return Fire::Wait;
        };
        // If an inherent method on a primitive int/float mismatches the explicit argument count (e.g. `{integer}`
        // deferred until unified with `usize`, picking 2-arg `core::num::<impl usize>::ilog(self, base)` on 0-arg
        // `y_unit_size.ilog()` when 1-arg trait `v_frame::math::ILog::ilog(self)` is in scope), fall back to an
        // in-scope trait method matching exact arity (`rav1e-0.8.1/src/lrf.rs:1429`).
        if pick.trait_.is_none() {
            let step_ty = pick.steps.get(pick.step).map_or(rr, |&(s, _)| self.shallow(s));
            if matches!(self.kind(step_ty), tk::INT | tk::UINT | tk::FLOAT) {
                let want_arity = args.len() + 1;
                let item_arity = |chk: &Chk<'_>, def: u32| -> Option<usize> {
                    let sig = chk.w.ty_of.get(def as usize).copied().unwrap_or(0);
                    (sig != 0 && chk.kind(sig) == tk::FN_PTR)
                        .then(|| chk.s.tcx.list(chk.ent(sig)[1]).len().saturating_sub(2))
                };
                if item_arity(self, pick.item).is_some_and(|n| n != want_arity)
                    && let Some(tpick) = self.probe_traits_only(bi, g, rr, name, Some(pick.steps.clone()))
                    && item_arity(self, tpick.item) == Some(want_arity)
                {
                    pick = tpick;
                }
            }
        }
        if self.bi[bi].waiting_method == g {
            self.bi[bi].waiting_method = crate::ast::NONE;
            self.bi[bi].probe_limit = crate::ast::NONE;
        }
        let item = pick.item;
        let mut fargs = self.fresh_args(item);
        // Turbofish (a const argument replaces the const parameter's placeholder).
        if b.fl(seg) & k::F_ANGLE != 0 {
            let given = self.seg_args(bi, seg).unwrap_or_default();
            let own = self.w.gen_own[item as usize] as usize;
            let off = fargs.len().saturating_sub(own);
            for (j, a) in given.into_iter().enumerate() {
                match (a, fargs.get(off + j).copied()) {
                    (Some(a), Some(_)) if a & concorde_ty::consts::CONST_TAG != 0 => fargs[off + j] = a,
                    (Some(a), Some(v)) => self.unify(v, a),
                    _ => {}
                }
            }
        }
        let Some((ins, out)) = self.inst_sig(bi, item, &fargs) else { return Fire::Done };
        // The receiver, adjusted, is the first input.
        self.unify(ins[0], pick.adjusted);
        let recv_g = base + recv;
        self.record_receiver_adjust(recv_g, &pick);
        // Each overloaded step of the autoderef up to the pick is an obligation (rustc registers `T: Deref` for it):
        // one on a type with unknowns is selected now and decides them (`Bar<_>` derefs only through `impl Deref
        // for Bar<u8>`, so `bar.my_fn2()` found on its `dyn` target makes the `_` `u8`).
        for si in 1..=pick.step.min(pick.steps.len().saturating_sub(1)) {
            let (prev, ov) = (pick.steps[si - 1].0, pick.steps[si].1);
            if ov && self.s.tcx.arg_flags(prev) & concorde_ty::consts::tf::HAS_INFER != 0 {
                self.solve_trait(bi, self.lang.deref, &[prev], true);
            }
        }
        // The method's obligations go first, so they are selected before the arguments coerce (rustc's
        // `resolve_vars_with_obligations` at each argument): `T: Borrow<?Q>` decides `?Q = T` before `&small_next`
        // (`&&T`) meets `&?Q` in `large_set.contains(&small_next)`, which would make `?Q` the reference.
        let n0 = self.pend.len();
        self.register_preds(bi, item, &fargs);
        let n1 = self.pend.len();
        // The arguments are the inputs after the receiver (a splatted `self` is the receiver itself).
        // (A C-variadic method, `extern "C" fn add(&self, a: i32, ap: ...)`, keeps its variadic bit.)
        let full = self.sig_hdr(item);
        let hdr = match concorde_ty::consts::fnh::splat(full) {
            Some(k) if k > 0 => (k as u32) << concorde_ty::consts::fnh::SPLAT_SHIFT,
            _ => 0,
        } | (full & concorde_ty::consts::fnh::VARIADIC);
        self.call_args(bi, g, args, &ins[1..], out, hdr);
        if n1 < self.pend.len() {
            self.args_wait_for_selection(n0, n1, ins[0]);
        }
        self.callee.insert(g, Callee { def: item, args: fargs });
        Fire::Done
    }

    /// An argument whose formal type is an unresolved variable `?T` that either a non-`&mut` receiver (`ins[0]`, e.g.
    /// `Option::<&[u8]>::unwrap_or(&[])` in object's ELF `imports`, when the argument is an array ref that may unsize)
    /// or one of the method's obligations names as a trait argument (`fn join<Separator>(&self, sep: Separator) where
    /// Self: Join<Separator>`) waits in phase 0 for the receiver or obligation's selection to decide `?T`, then coerces
    /// (`n0..n1` are the method's obligations, the coercion sites follow them).
    ///
    /// Note: `&mut self` receivers (`Vec::push(&mut self, v)`) are intentionally excluded because a local container's
    /// element type `?T` is decided by its first `push` argument, not by the receiver (`logos-codegen`
    /// `fragments.push(&str)` followed by `fragments.push(&String)`).
    fn args_wait_for_selection(&mut self, n0: usize, n1: usize, recv_in: u32) {
        let r = self.shallow(recv_in);
        let recv_is_mut = self.kind(r) == tk::REF_MUT;
        for j in n1..self.pend.len() {
            let q = self.pend[j];
            if q.kind != pk::COERCE || q.c != crate::cx::cm::PLAIN {
                continue;
            }
            let to = self.shallow(q.b);
            if !self.is_unresolved_var(to) {
                continue;
            }
            let Some((v, _)) = self.s.tcx.as_infer(to) else { continue };
            let recv_decides = !recv_is_mut && self.mentions_var(recv_in, v);
            let named = recv_decides
                || (n0..n1).any(|k| {
                    let o = self.pend[k];
                    if o.kind == pk::PROJ {
                        // A closure's `FnOnce::Output == ?U` (e.g. `superclass.map_or(ptr::null(), |c| c)`) does not
                        // decide `?U` ahead of earlier arguments (`default: U`); rustc checks `default` first so
                        // `ptr::null()` sets `?U = *const ?T` and `|c| c` coerces `&AnyClass -> *const AnyClass`.
                        // Exception: an array-ref `default` like `&[]` in `opt.map_or(&[], |xs| &xs[..])` waits for
                        // the closure to decide `&[T]` so `&[]` can unsize to a slice.
                        let is_fn_once_out =
                            self.lang.fn_once_output != crate::ast::NONE && self.ent(o.a)[1] == self.lang.fn_once_output;
                        let self_ty = self.list_ref(self.ent(o.a)[2]).first().copied();
                        let is_closure_ret = is_fn_once_out
                            && self_ty.is_some_and(|s| {
                                let ss = self.shallow(s);
                                matches!(self.kind(ss), tk::CLOSURE | tk::INFER)
                            });
                        return (!is_closure_ret || self.is_array_ref(q.a)) && self.shallow(o.b) == to;
                    }
                    if o.kind != pk::OBLIG {
                        return false;
                    }
                    let n_args = self.list_ref(o.b).len();
                    (1..n_args).any(|idx| {
                        let x = self.list_ref(o.b)[idx];
                        self.shallow(x) == to
                    })
                });
            if named {
                self.pend[j].c = crate::cx::cm::DECIDED_EARLIER;
            }
        }
    }
}
