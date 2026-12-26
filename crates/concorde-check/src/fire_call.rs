//! Calls: fn items, constructors, fn pointers, closures, and overloaded calls through `Fn*` bounds.

use crate::ast::{NONE, k};
use crate::cx::{Adj, Callee, Chk, cm, pk};
use crate::errors::ek;
use crate::fire::Fire;
use concorde_resolve::consts::dk;
use concorde_ty::consts::tk;
use concorde_ty::solve_cpu::Status;

/// Copies `s` into `stack` when it fits, else into `heap`, detaching its lifetime from `self.s.tcx`.
#[inline]
pub(crate) fn copy_list<'a, const N: usize>(s: &[u32], stack: &'a mut [u32; N], heap: &'a mut Vec<u32>) -> &'a [u32] {
    if s.len() <= N {
        stack[..s.len()].copy_from_slice(s);
        &stack[..s.len()]
    } else {
        *heap = s.to_vec();
        heap.as_slice()
    }
}

/// Whether closure `n` has a parameter without a type annotation (whose type the expected signature gives).
fn untyped_params(b: &crate::ast::Body, n: u32) -> bool {
    b.children(n).any(|c| b.kind[c as usize] == k::PARAM && b.fl(c) & k::F_HAS_TY == 0)
}

impl Chk<'_> {
    /// Arguments are coercion sites to the formal inputs; the call's type is the output.
    /// `hdr` is the callee's `FN_PTR` header for the inputs `ins` (C-variadic, the `#[rustc_splat]` input).
    pub fn call_args(&mut self, bi: usize, g: u32, args: &[u32], ins: &[u32], out: u32, hdr: u32) {
        let variadic = hdr & concorde_ty::consts::fnh::VARIADIC != 0;
        // `#[rustc_splat] t: (A, B)`: the arguments at its place are the tuple's elements, one by one (as many as the
        // others leave; the tuple is made of them, so `T: Tuple` is inferred from them).
        let splat;
        let ins = match concorde_ty::consts::fnh::splat(hdr) {
            Some(k) if k < ins.len() && args.len() + 1 >= ins.len() => {
                let n = args.len() + 1 - ins.len();
                let vars: Vec<u32> = (0..n).map(|_| self.fresh()).collect();
                let tup = self.tuple(&vars);
                self.unify(ins[k], tup);
                splat = [&ins[..k], &vars[..], &ins[k + 1..]].concat();
                &splat[..]
            }
            _ => ins,
        };
        let base = self.bi[bi].base;
        if args.len() != ins.len() && !(variadic && args.len() >= ins.len()) {
            self.stats.mismatches += 1;
            self.type_err(bi, ek::ARGS, g, args.len() as u32, ins.len() as u32);
        }
        if args.is_empty() {
            self.finish_call_ret(g, out);
            return;
        }
        // A call in an expected position (an argument, a field's value, ..: rule 782) whose input `?T` is in its output:
        // rustc coerces the argument to the input its expected output gives (`gid(Some(gbox(d)))` against
        // `Option<Box<dyn Tr>>`: `Some`'s argument to `Box<dyn Tr>`). Where the expected type is known already, rule
        // 720 gives the targets; rule 782 makes the arguments wait for an expected type that comes later.
        let expected = self.in_expected_position(bi, g - base);
        // Each argument coerces to its expected input where the call has an expectation (rule 720).
        let opt_targets = self.arg_targets_opt(bi, g, ins, out);
        let (ins, rvalue): (&[u32], &[Option<u32>]) = match &opt_targets {
            Some((t, r)) => (t.as_slice(), r.as_slice()),
            None => (ins, &[]),
        };
        for (j, &a) in args.iter().enumerate() {
            let ga = base + a;
            let at = self.ty[ga as usize];
            if let Some(&inp) = ins.get(j) {
                if let Some(Some(e)) = rvalue.get(j).copied() {
                    self.expect_at.insert(ga, (e, true));
                }
                self.coerce_site(bi, ga, at, inp);
                // `c` (`fire_coerce`, `cm`): the pointee `?T` is in another input too, is the output, or both; an earlier
                // input decides `?T`; an argument that could unsize waits for the expected output (rule 782).
                // A call in an expected position whose `&?T` input's `?T` is the output, and in no other input, waits
                // for its expected output to decide `?T` (rule 782, as an expected type known now does: rule 720).
                // Not with `?T` in another input, which rustc checks in order: std's `Box::into_raw(mem::replace(&mut
                // self.0, Box::new(())))` in `RewrapBox::take_box` made `?T` the `Box<()>` of the second argument.
                if self.s.tcx.arg_flags(inp) & concorde_ty::consts::tf::HAS_INFER != 0 {
                    let to_out = self.pointee_is_output(inp, out);
                    let c = if self.shared_pointee(ins, j) || self.pointee_in_oblig(bi, inp) {
                        if to_out { cm::POINTEE_SHARED_OUT } else { cm::SHARED_POINTEE }
                    } else if to_out {
                        if expected {
                            self.ref_expect.insert(g, ());
                        }
                        cm::POINTEE_OUT
                    } else if self.decided_earlier(ins, j) {
                        cm::DECIDED_EARLIER
                    } else if expected && self.input_in_output(inp, out) {
                        self.ref_expect.insert(g, ());
                        cm::ARG_EXPECTED
                    } else {
                        cm::PLAIN
                    };
                    if c != cm::PLAIN {
                        self.pend.last_mut().unwrap().c = c;
                    }
                }
            }
        }
        self.finish_call_ret(g, out);
    }

    /// Binds call node `g`'s type to `out`. If `out` is `!` while `self.ty[g]` was already unified to a concrete
    /// non-`!` expected type `prev`, restores `self.ty[g] = !` and records `Adj::NeverToAny` (`coerce_to = prev`)
    /// so lowering never mistakes a `-> !` callee for returning `prev` (e.g. an `sret` tuple).
    fn finish_call_ret(&mut self, g: u32, out: u32) {
        let t = self.ty[g as usize];
        let sout = self.shallow(out);
        if self.kind(sout) == tk::NEVER {
            let st = self.shallow(t);
            if !self.is_infer(st) && self.kind(st) != tk::NEVER {
                self.ty[g as usize] = concorde_ty::consts::ty::NEVER;
                self.coerce_to.insert(g, st);
                self.record_adj(g, crate::cx::Adj::NeverToAny);
                return;
            }
        }
        self.unify(t, out);
    }

    /// Whether input `j` is `&?T` / `&mut ?T` with `?T` also in another input (`mem::swap(x: &mut T, y: &mut T)`,
    /// `mem::replace(dest: &mut T, src: T)`): the argument's coercion may wait for the others to decide `?T`
    /// (`fire_coerce`), as rustc checks them in order.
    fn shared_pointee(&mut self, ins: &[u32], j: usize) -> bool {
        let t = self.shallow(ins[j]);
        if !matches!(self.kind(t), tk::REF | tk::REF_MUT) {
            return false;
        }
        let pt = self.shallow(self.ent(t)[1]);
        let Some((v, _)) = self.s.tcx.as_infer(pt) else { return false };
        if !self.is_unresolved_var(pt) {
            return false;
        }
        ins.iter().enumerate().any(|(k, &x)| k != j && self.mentions_var(x, v))
    }

    /// Whether `inp` is `&?T` / `&mut ?T` with `?T` a non-`Self` argument of a live `pk::OBLIG` in `bi`
    /// (`HasAttrs::get_attrs(def, &ecx.tcx)` where `DefId: HasAttrs<?T>` decides `?T = TyCtxt` so `&TyCtxtAt`
    /// deref-coerces to `&TyCtxt` instead of unifying `?T = TyCtxtAt`).
    fn pointee_in_oblig(&mut self, bi: usize, inp: u32) -> bool {
        let t = self.shallow(inp);
        if !matches!(self.kind(t), tk::REF | tk::REF_MUT) {
            return false;
        }
        let pt = self.shallow(self.ent(t)[1]);
        if !self.is_unresolved_var(pt) {
            return false;
        }
        self.has_live_pend(bi as u32, |c, _, q| {
            q.kind == pk::OBLIG && {
                let n_args = c.list_ref(q.b).len();
                (1..n_args).any(|idx| {
                    let x = c.list_ref(q.b)[idx];
                    c.shallow(x) == pt
                })
            }
        })
    }

    /// Whether `t` is a reference to an array (`&[u8; 0]`, the type of `b""`), which may unsize to a slice.
    pub(crate) fn is_array_ref(&mut self, t: u32) -> bool {
        let s = self.shallow(t);
        if !matches!(self.kind(s), tk::REF | tk::REF_MUT) {
            return false;
        }
        let pt = self.shallow(self.ent(s)[1]);
        self.kind(pt) == tk::ARRAY
    }

    /// Whether input `j` is an unresolved variable `?T` that an earlier input also holds (`mem::replace(dest: &mut T,
    /// src: T)`): rustc checks the arguments in order, so the earlier one decides `?T` and this one coerces to it.
    fn decided_earlier(&mut self, ins: &[u32], j: usize) -> bool {
        let t = self.shallow(ins[j]);
        let Some((v, _)) = self.s.tcx.as_infer(t) else { return false };
        if !self.is_unresolved_var(t) {
            return false;
        }
        ins[..j].iter().any(|&x| self.mentions_var(x, v))
    }

    pub fn fire_call(&mut self, i: usize) -> Fire {
        let p = self.pend[i];
        let bi = p.body as usize;
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        let g = p.node;
        let kids = b.kid_list(g - base);
        let (callee, args) = (kids[0], &kids[1..]);
        let ct = self.ty[(base + callee) as usize];
        let Some(h) = self.head(ct) else { return Fire::Wait };
        let e = self.ent(h);
        match e[0] {
            tk::FN_DEF => {
                let (mut fargs_stack, mut fargs_heap) = ([0u32; 8], Vec::new());
                let fargs = copy_list(self.list_ref(e[2]), &mut fargs_stack, &mut fargs_heap);
                // A delegated fn's call of a callee that takes `self`, with a target: the target's tail is the
                // receiver, adjusted toward the callee alone (`prep/deleg.rs`).
                let recv = b.fl(g - base) & crate::prep::deleg_body::F_DELEG_CALL != 0
                    && !args.is_empty()
                    && self.f.deleg.get(&self.bi[bi].def).is_some_and(|x| x.method && x.target);
                let pick = if recv {
                    let Some(steps) = self.deleg_autoderef(bi, base + args[0]) else { return Fire::Wait };
                    match self.probe_fixed(bi, e[1], steps) {
                        Some(p) => Some(p),
                        None if self.phase >= 2 => {
                            self.unsupported(bi, "fn delegation: the target does not fit the callee's `self`");
                            return Fire::Done;
                        }
                        None => return Fire::Wait,
                    }
                } else {
                    None
                };
                // The other arguments the target maps (`Self`-typed in the trait item): receivers too, toward the
                // callee's input with the receiver's bindings, when that is known.
                let mut mapped: Vec<(usize, crate::probe::Pick)> = vec![];
                if let Some(p) = &pick {
                    let ms = self.f.deleg.get(&self.bi[bi].def).map(|x| x.mapped.clone()).unwrap_or_default();
                    let decl = self.w.ty_of[e[1] as usize];
                    let decl = self.list(self.ent(decl)[1]);
                    for (j, &a) in args.iter().enumerate().skip(1) {
                        if !ms.get(j).copied().unwrap_or(false) || 1 + j >= decl.len() {
                            continue;
                        }
                        let Some(steps) = self.deleg_autoderef(bi, base + a) else { return Fire::Wait };
                        let want = self.s.tcx.subst(decl[1 + j], &p.pbind);
                        let want = self.resolve(want);
                        if self.s.tcx.flags(want)
                            & (concorde_ty::consts::tf::HAS_PARAM | concorde_ty::consts::tf::HAS_INFER)
                            != 0
                        {
                            continue;
                        }
                        if let Some(q) = self.adjust_to(e[1], want, steps) {
                            mapped.push((j, q));
                        }
                    }
                }
                let Some((ins, out, hdr, ctor)) = self.fn_def_call_sig(bi, e[1], fargs) else { return Fire::Done };
                if let Some(p) = pick {
                    self.unify(ins[0], p.adjusted);
                    self.record_receiver_adjust(base + args[0], &p);
                    if mapped.is_empty() {
                        let variadic = hdr & concorde_ty::consts::fnh::VARIADIC;
                        self.call_args(bi, g, &args[1..], &ins[1..], out, variadic);
                        return Fire::Done;
                    }
                    for (j, &a) in args.iter().enumerate().skip(1) {
                        let ga = base + a;
                        if let Some((_, q)) = mapped.iter().find(|m| m.0 == j) {
                            self.unify(ins[j], q.adjusted);
                            self.record_receiver_adjust(ga, q);
                        } else if let Some(&inp) = ins.get(j) {
                            let at = self.ty[ga as usize];
                            self.coerce_site(bi, ga, at, inp);
                        }
                    }
                    self.finish_call_ret(g, out);
                    return Fire::Done;
                }
                let n0 = self.pend.len();
                // `#[rustc_legacy_const_generics(1)]` (`vshrn_n_u16(a, 4)`): the arguments at those positions are the
                // fn's const generic arguments, typed as its const parameters (the lowering evaluates them).
                let facts = self.f;
                let legacy: Option<&[u32]> = if ctor || facts.legacy_const.is_empty() {
                    None
                } else {
                    facts.legacy_const.get(&e[1]).map(Vec::as_slice)
                };
                let kept: Vec<u32>;
                let args = match legacy {
                    // (Only in that form: `foo::<{ 1 + 1 }>(a, b)` passes the inputs alone.)
                    Some(pos)
                        if args.len() == ins.len() + pos.len() && pos.iter().all(|&p| (p as usize) < args.len()) =>
                    {
                        let consts: Vec<u32> = self
                            .f
                            .param_defs
                            .get(&e[1])
                            .map(|ps| ps.iter().filter_map(|pd| self.f.const_param_ty.get(pd).copied()).collect())
                            .unwrap_or_default();
                        for (k, &p) in pos.iter().enumerate() {
                            if let Some(&ct) = consts.get(k) {
                                let at = self.ty[(base + args[p as usize]) as usize];
                                self.unify(at, ct);
                            }
                        }
                        kept = args
                            .iter()
                            .enumerate()
                            .filter(|(j, _)| !pos.contains(&(*j as u32)))
                            .map(|x| *x.1)
                            .collect();
                        &kept[..]
                    }
                    _ => args,
                };
                self.expected_pointee_inputs(bi, g, &ins, out);
                self.call_args(bi, g, args, &ins, out, hdr);
                if ctor {
                    // A closure given to a constructor (`Some(|p| ..)`) is checked against the expected field type
                    // (rustc's expectation through the constructor's output): its coercion waits for the field type,
                    // so `Option<unsafe fn(*mut u8)>` makes it a fn pointer with known inputs instead of the field
                    // type becoming the closure.
                    // A reference to an array likewise (`before == Some(b"")` with `before: Option<&[u8]>`: the
                    // comparison's right side is checked against `Option<&[u8]>`, so the literal unsizes; rustc's
                    // expectation again).
                    for j in n0..self.pend.len() {
                        let q = self.pend[j];
                        if q.kind != pk::COERCE {
                            continue;
                        }
                        let n = q.node - base;
                        let closure = b.kind[n as usize] == k::E_CLOSURE && untyped_params(b, n);
                        // A fn item likewise (`lower(Box::new(Foo(useful)))` with a `Foo<for<'a> fn(&'a u8)>`
                        // parameter: it reifies to the field's fn pointer type).
                        let fn_item = {
                            let a = self.shallow(q.a);
                            self.kind(a) == tk::FN_DEF
                        };
                        if closure || fn_item || self.is_array_ref(q.a) {
                            self.pend[j].c = cm::EXPECT;
                        }
                    }
                }
                Fire::Done
            }
            tk::FN_PTR => {
                self.call_fn_ptr(bi, g, args, e[1]);
                Fire::Done
            }
            tk::CLOSURE => {
                let sig = {
                    let a = self.list_ref(e[2]);
                    a[a.len() - 2]
                };
                let (mut sl_stack, mut sl_heap) = ([0u32; 10], Vec::new());
                let sl = copy_list(self.list_ref(self.ent(sig)[1]), &mut sl_stack, &mut sl_heap);
                let n0 = self.pend.len();
                self.call_args(bi, g, args, &sl[1..sl.len() - 1], sl[sl.len() - 1], 0);
                // When calling a local closure whose parameter is still an inference variable (`let c = |a| cr(a);
                // c(&[0; 5]); c(&[3, 0]);`), let the closure body's own constraints decide the parameter type before
                // a coercible argument (`&[T; N]`, `&String`, etc.) locks it onto a concrete uncoerced type.
                for j in n0..self.pend.len() {
                    let q = self.pend[j];
                    if q.kind == pk::COERCE && q.c == cm::PLAIN {
                        let to = self.shallow(q.b);
                        if self.is_unresolved_var(to) {
                            self.pend[j].c = cm::DECIDED_EARLIER;
                        }
                    }
                }
                Fire::Done
            }
            _ => self.overloaded_call(i, h, args),
        }
    }

    /// Autoderefs a delegated-call receiver/mapped argument (`None` if Phase 0 should wait on inference).
    fn deleg_autoderef(&mut self, bi: usize, ga: u32) -> Option<Vec<(u32, bool)>> {
        let at = self.ty[ga as usize];
        let rs = self.shallow(at);
        if self.is_infer(rs) && self.phase == 0 {
            return None;
        }
        let rr = self.resolve(at);
        let (steps, stuck) = self.autoderef(bi, rr);
        (!(stuck && self.phase == 0)).then_some(steps)
    }

    fn fn_def_call_sig(&mut self, bi: usize, def: u32, fargs: &[u32]) -> Option<(crate::sig::SigIns, u32, u32, bool)> {
        let ctor = matches!(self.w.kind(def), dk::STRUCT | dk::VARIANT);
        let (ins, out) = if ctor { self.ctor_sig(bi, def, fargs)? } else { self.inst_sig(bi, def, fargs)? };
        let hdr = if ctor { 0 } else { self.sig_hdr(def) };
        Some((ins, out, hdr, ctor))
    }

    fn call_fn_ptr(&mut self, bi: usize, node: u32, args: &[u32], list_id: u32) {
        let (mut l_stack, mut l_heap) = ([0u32; 10], Vec::new());
        let l = copy_list(self.list_ref(list_id), &mut l_stack, &mut l_heap);
        self.call_args(bi, node, args, &l[1..l.len() - 1], l[l.len() - 1], l[0]);
    }

    fn record_overloaded_derefs(&mut self, bi: usize, node: u32, steps: &[bool]) {
        if let Some(last) = steps.iter().rposition(|&ov| ov) {
            let base = self.bi[bi].base;
            let callee = base + self.bodies[bi].first_kid(node - base).unwrap();
            for &ov in &steps[..=last] {
                self.record_adj(callee, Adj::Deref { overloaded: ov });
            }
        }
    }

    /// Whether the ADT `t` has an `Fn*` impl of its own (it is called, not dereferenced).
    fn own_fn_impl(&mut self, bi: usize, t: u32) -> bool {
        let v = self.fresh();
        !matches!(self.solve_trait(bi, self.lang.fn_once, &[t, v], false), Status::No | Status::Err)
    }

    /// The inputs of a fn pointer, a fn item or a closure whose signature is known (`None` for other callees).
    fn callable_inputs(&mut self, bi: usize, t: u32) -> Option<crate::sig::SigIns> {
        let e = self.ent(t);
        match e[0] {
            tk::FN_PTR => {
                let l = self.list_ref(e[1]);
                Some(crate::sig::SigIns::from_slice(&l[1..l.len() - 1]))
            }
            tk::FN_DEF => {
                let (mut fargs_stack, mut fargs_heap) = ([0u32; 8], Vec::new());
                let fargs = copy_list(self.list_ref(e[2]), &mut fargs_stack, &mut fargs_heap);
                self.fn_def_call_sig(bi, e[1], fargs).map(|(ins, _, _, _)| ins)
            }
            tk::CLOSURE => {
                let sig_raw = {
                    let a = self.list_ref(e[2]);
                    a[a.len() - 2]
                };
                let sig = self.shallow(sig_raw);
                if self.kind(sig) != tk::FN_PTR {
                    return None;
                }
                let sl = self.list_ref(self.ent(sig)[1]);
                Some(crate::sig::SigIns::from_slice(&sl[1..sl.len() - 1]))
            }
            _ => None,
        }
    }

    /// Whether `t` is an `async` closure: its output is the coroutine of its body (`consts::coro::CL_BODY`).
    pub fn is_async_closure(&mut self, t: u32) -> bool {
        let t = self.shallow(t);
        if self.kind(t) != tk::CLOSURE {
            return false;
        }
        let a = self.list_ref(self.ent(t)[2]);
        let Some(&sig) = a.get(a.len().wrapping_sub(2)) else {
            return false;
        };
        let sig = self.shallow(sig);
        if self.kind(sig) != tk::FN_PTR {
            return false;
        }
        let out = *self.list_ref(self.ent(sig)[1]).last().unwrap_or(&0);
        let out = self.shallow(out);
        self.s.tcx.coro_of(out).is_some_and(|c| c.cl == concorde_ty::consts::coro::CL_BODY)
    }

    /// The header word of fn `def`'s signature (`fnh`; 0 without one).
    pub fn sig_hdr(&self, def: u32) -> u32 {
        let t = self.w.ty_of.get(def as usize).copied().unwrap_or(0);
        if t == 0 || self.s.tcx.kind(t) != tk::FN_PTR { 0 } else { self.s.tcx.list(self.s.tcx.ent(t)[1])[0] }
    }

    /// `f(args)` where `f: Fn*(A..) -> R`: select the trait, project `FnOnce::Output`.
    fn overloaded_call(&mut self, i: usize, callee_ty: u32, args: &[u32]) -> Fire {
        // The callee is autodereferenced to the callable (`f: &mut F` calls through `F`, like rustc's autoderef steps).
        // A box is too: rustc calls `<Box<F> as Fn*>` there, which forwards to `F`, but whether the impl applies and
        // what the inputs are is decided by its nested `F: Fn*<Args>`, which a selection does not look at.
        let mut callee_ty = callee_ty;
        let p = self.pend[i];
        let bi = p.body as usize;
        let base = self.bi[bi].base;
        // Each step: whether it went through an overloaded `Deref` (an `Arc<Box<F>>` callee is called through
        // `Arc::deref`: rustc's callee autoderef; the lowering peels references and boxes itself, not those).
        let mut steps: Vec<bool> = vec![];
        for _ in 0..16 {
            let e = self.ent(callee_ty);
            let (inner, ov) = match e[0] {
                tk::REF | tk::REF_MUT => (e[1], false),
                tk::ADT if e[1] == self.lang.boxed => match self.list_ref(e[2]).first().copied() {
                    Some(x) => (x, false),
                    None => break,
                },
                tk::ADT if !self.own_fn_impl(bi, callee_ty) => match self.deref_step(bi, callee_ty) {
                    Some((x, true)) => (x, true),
                    _ => break,
                },
                _ => break,
            };
            if self.head(inner).is_none() {
                let _ = self.drain_own_resolves(inner);
            }
            match self.head(inner) {
                Some(h) => callee_ty = h,
                None if self.phase < 2 => return Fire::Wait,
                None => break,
            }
            steps.push(ov);
        }
        let ats: Vec<u32> = args.iter().map(|&a| self.ty[(base + a) as usize]).collect();
        // The formal inputs come from the bound (`F: Fn(&T, &T) -> bool`), the arguments are coercion sites to them.
        // A fn pointer, fn item or closure reached through references or boxes (`(&f)(&s)` with `f: fn(&str)`) has
        // them in its type: the builtin `Fn*` selection does not report them, so an argument would unify with a fresh
        // input and skip its coercion (`&String` passed where `&str` was expected).
        let known = self.callable_inputs(bi, callee_ty).filter(|ins| ins.len() == ats.len());
        let formals: crate::sig::SigIns = match known {
            Some(ins) => ins,
            None => crate::sig::SigIns::Heap(ats.iter().map(|_| self.fresh()).collect()),
        };
        let mut tup = self.tuple(&formals);
        let mut chosen = None;
        let mut bound_formals = true;
        // The `Fn*` traits first, then `AsyncFn*` (a call through `F: AsyncFn(A) -> R` returns its future).
        let [afn, afn_mut, afn_once] = self.lang.async_fns;
        let [m_fn, m_fn_mut, m_fn_once, m_afn, m_afn_mut, m_afn_once] = self.lang.fn_call_methods;
        let (ref_fut, once_fut, fn_out) =
            (self.lang.call_ref_future, self.lang.call_once_future, self.lang.fn_once_output);
        let mut order = [
            (self.lang.fn_, "function::Fn::call", m_fn, fn_out),
            (self.lang.fn_mut, "function::FnMut::call_mut", m_fn_mut, fn_out),
            (self.lang.fn_once, "function::FnOnce::call_once", m_fn_once, fn_out),
            (afn, "async_function::AsyncFn::async_call", m_afn, ref_fut),
            (afn_mut, "async_function::AsyncFnMut::async_call_mut", m_afn_mut, ref_fut),
            (afn_once, "async_function::AsyncFnOnce::async_call_once", m_afn_once, once_fut),
        ];
        // An `async` closure prefers `AsyncFn*` (rustc's `try_overloaded_call_traits`): its `Fn*` calls return the
        // by-move future.
        let is_async_cl = self.is_async_closure(callee_ty);
        if is_async_cl {
            order.rotate_left(3);
        }
        let sync = [self.lang.fn_, self.lang.fn_mut, self.lang.fn_once];
        let mut sync_may = false;
        for pass in 0..2 {
            // An `Fn*` trait that may hold keeps the `AsyncFn*` ones out (rustc takes the first trait whose obligation
            // may hold): `(&mut self.f)(cx)` with `F: FnMut(&mut Context<'_>) -> Poll<T>` took `AsyncFnMut` through
            // its blanket impl, whose `CallRefFuture` does not normalize.
            sync_may = false;
            for (tr, name, call_def, out_item) in order {
                if tr == NONE || out_item == NONE {
                    continue;
                }
                let is_sync = sync.contains(&tr);
                if !is_sync && sync_may && !is_async_cl {
                    continue;
                }
                let st = self.solve_trait(bi, tr, &[callee_ty, tup], true);
                if st == Status::Ok {
                    chosen = Some((name, call_def, out_item));
                    break;
                }
                sync_may |= is_sync && st == Status::Ambig;
            }
            if chosen.is_some() || pass == 1 {
                break;
            }
            bound_formals = false;
            tup = self.tuple(&ats);
        }
        // A call through references/boxes/`Deref` to a fn pointer or fn item that does not implement `Fn*`
        // (`unsafe fn(...)`, `extern "C" fn(...)`, C-variadic fn): call its signature directly.
        if chosen.is_none() && !sync_may {
            let ce = self.ent(callee_ty);
            if ce[0] == tk::FN_PTR {
                self.call_fn_ptr(bi, p.node, args, ce[1]);
                self.record_overloaded_derefs(bi, p.node, &steps);
                return Fire::Done;
            }
            if ce[0] == tk::FN_DEF {
                let (mut fargs_stack, mut fargs_heap) = ([0u32; 8], Vec::new());
                let fargs = copy_list(self.list_ref(ce[2]), &mut fargs_stack, &mut fargs_heap);
                if let Some((ins, out, hdr, _)) = self.fn_def_call_sig(bi, ce[1], fargs) {
                    self.call_args(bi, p.node, args, &ins, out, hdr);
                    self.record_overloaded_derefs(bi, p.node, &steps);
                    return Fire::Done;
                }
            }
        }
        let Some((name, call_def, out_item)) = chosen else {
            if self.phase >= 1 {
                self.stats.mismatches += 1;
                self.type_err(bi, ek::CALL, p.node, callee_ty, 0);
                return Fire::Done;
            }
            return Fire::Wait;
        };
        // Register `FnOnce::Output` projection before argument coercions, and mark unresolved formal inputs
        // `cm::ARG_EXPECTED` so an outer expected return type (e.g. `let _: IResult<&[u8], ..> = length_data(..)(b"...")`
        // in `nom-7`) resolves `?I = &[u8]` before `&[u8; N]` locks `?I` without unsizing.
        let out = self.fresh();
        let alias = self.mk_alias(out_item, &[callee_ty, tup]);
        self.push_proj(bi, alias, out);
        let t = self.ty[p.node as usize];
        let st = self.shallow(t);
        let call_has_expect =
            !self.is_infer(st) || self.ref_expect.contains_key(&p.node) || self.in_expected_position(bi, p.node - base);
        self.unify(t, out);
        for (j, &a) in args.iter().enumerate() {
            let ga = base + a;
            if bound_formals {
                let n0 = self.pend.len();
                self.coerce_site(bi, ga, ats[j], formals[j]);
                if call_has_expect
                    && self.pend.len() > n0
                    && self.pend[n0].kind == pk::COERCE
                    && self.pend[n0].c == cm::PLAIN
                {
                    let formal_ty = self.shallow(formals[j]);
                    if self.is_unresolved_var(formal_ty) {
                        self.ref_expect.insert(p.node, ());
                        self.pend[n0].c = cm::ARG_EXPECTED;
                    }
                }
            }
        }
        let d = if call_def != 0 { call_def } else { self.f.lookup(&format!("core::ops::{name}")) };
        if d != NONE {
            self.callee.insert(p.node, Callee { def: d, args: vec![callee_ty, tup] });
        }
        // The callee's derefs up to its last overloaded one are its adjustments (the lowering applies them, then
        // peels the rest).
        self.record_overloaded_derefs(bi, p.node, &steps);
        Fire::Done
    }
}
