//! Closures: a closure type `CLOSURE(def, [parent args.., kind, sig, upvars])` with variables for the parameters and
//! the return type. The signature is not deduced here: it is the pending `Fn*` obligations and projections on the
//! closure's type that bind the variables, once the closure has been unified with the type parameter they mention
//! (this is rustc's "deduce from pending obligations", done by the rounds themselves). Captures are `capture.rs`.

use crate::ast::{NONE, k};
use crate::cx::{Chk, pk};
use concorde_resolve::consts::res;
use concorde_ty::consts::{tk, ty};

/// Stand-in defs of closures are unique over the process (solver caches are keyed by them).
static NEXT_CLOSURE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Takes `n` closure numbers no checker will give out (a closure's stand-in def is the world's def count plus one of
/// them): where closures from another world's typed bodies go (`remap::DefMap`). Returns the first.
pub fn reserve_closures(n: u32) -> u32 {
    NEXT_CLOSURE.fetch_add(n, std::sync::atomic::Ordering::Relaxed)
}

/// Makes the process-wide counter give out numbers from `n` on at least: the closure defs of a world with `n_defs`
/// defs below `n_defs + n` are taken (an import renumbered its chunks' closures there, `merge::Import`, and the
/// signature consts' check took the numbers after them, `Chk::closure_next`).
pub fn note_closures_used(n: u32) {
    NEXT_CLOSURE.fetch_max(n, std::sync::atomic::Ordering::Relaxed);
}

impl Chk<'_> {
    /// `PARAM` types for all generics of `def` (parents first), the arguments a closure inherits.
    pub fn identity_args(&mut self, def: u32) -> Vec<u32> {
        let sym = self.f.impl_sym;
        crate::prep::synth::identity(self.f, self.w, &mut self.s.tcx, def, sym)
    }

    pub fn gen_closure(&mut self, bi: usize, n: u32) {
        let b = self.bodies[bi];
        let g = self.g(bi, n);
        let t = self.ty[g as usize];
        // A closure with a `yield` of its own is a coroutine (`#[coroutine]`; static ones may borrow across yields).
        let coro = crate::coroutine::has_own_yield(b, n);
        // An `async` closure returns its body, an `async` block (`prep::flatten::mark_async_closures`).
        let async_body = b.last_kid(n).is_some_and(|c| crate::coroutine::is_closure_like(b, c));
        if (b.fl(n) & k::F_ASYNC != 0 && !async_body) || (b.fl(n) & k::F_CL_STATIC != 0 && !coro) {
            return self.unsupported(bi, "async/static closure");
        }
        let kids = b.kid_list(n);
        let body = *kids.last().unwrap();
        let mut ins = vec![];
        for &c in &kids {
            if b.kind[c as usize] != k::PARAM {
                continue;
            }
            let ck_ = b.kid_list(c);
            let pat = ck_[0];
            let pt = match (b.fl(c) & k::F_HAS_TY != 0, ck_.get(1)) {
                (true, Some(&tn)) => self.lower_ty(bi, tn),
                _ => self.fresh(),
            };
            let gp = self.g(bi, pat);
            self.unify(self.pexp[gp as usize], pt);
            self.bm[gp as usize] = 0;
            let gc = self.g(bi, c);
            self.unify(self.ty[gc as usize], pt);
            ins.push(pt);
        }
        let mut annotated = b.fl(n) & k::F_CL_RET != 0;
        let ret = if annotated {
            let rt = kids
                .iter()
                .rev()
                .nth(1)
                .copied()
                .filter(|&x| (k::TY_PATH..=k::TY_TYPEOF).contains(&b.kind[x as usize]));
            match rt {
                Some(x) => self.lower_ty(bi, x),
                None => self.fresh(),
            }
        } else {
            self.fresh()
        };
        // An `async` closure's return type is its body's value type; the closure returns the body's coroutine.
        let ret = if annotated && async_body && b.fl(n) & k::F_ASYNC != 0 {
            annotated = false;
            let gb = self.g(bi, body);
            self.async_ret.insert(gb, ret);
            self.fresh()
        } else {
            ret
        };
        self.closure_ret.insert(g, ret);
        let marker = if coro {
            let resume = match ins.len() {
                0 => ty::UNIT,
                1 => ins[0],
                _ => {
                    self.unsupported(bi, "coroutine with several parameters");
                    ty::ERROR
                }
            };
            ins = vec![resume];
            Some(self.coro_marker(g, concorde_ty::consts::coro::PLAIN, resume, 0))
        } else {
            None
        };
        let bt = self.ty[self.g(bi, body) as usize];
        if async_body && b.fl(n) & k::F_ASYNC != 0 {
            // An `async` closure returns its body's coroutine.
            self.unify(ret, bt);
        } else if annotated {
            // A plain block body has the return type, its tail coerces to it (rule 1043, as a fn body's): rustc checks
            // a closure's body against its declared return type, so a `match` tail's arms unsize to `Box<dyn Tr>` one
            // by one (`|| -> Box<dyn Tr> { match k { 0 => Box::new(a), _ => gbox(b) } }`).
            let gb = self.g(bi, body);
            if marker.is_none()
                && b.kind[body as usize] == k::E_BLOCK
                && b.fl(body) & k::F_TRY == 0
                && Self::coro_block_flavor(b, body).is_none()
            {
                self.unify(bt, ret);
                self.tail_coerce[gb as usize] = true;
            }
            self.coerce_site(bi, gb, bt, ret);
        } else {
            // The body coerces to the return type the pending `Fn*` bound gives (rustc deduces the expected
            // signature first: `|buf| slot.insert(..)` against `-> &mut dyn Write` unsizes); in the first phase the
            // coercion waits for it instead of making the return type the body's.
            let gb = self.g(bi, body);
            self.push(pk::COERCE, bi, gb, bt, ret, crate::cx::cm::EXPECT);
        }
        let ct = self.closure_ty(bi, n, ins, ret, marker);
        self.unify(t, ct);
    }

    /// A new closure (or coroutine, with its `marker` kind) type for closure-like node `n`: its stand-in def, numbered
    /// and named per enclosing closure like rustc's def paths, over the generics of the owner.
    pub fn closure_ty(&mut self, bi: usize, n: u32, ins: Vec<u32>, ret: u32, marker: Option<u32>) -> u32 {
        let b = self.bodies[bi];
        let g = self.g(bi, n);
        let owner = self.bi[bi].def;
        // Numbering is per enclosing closure (or the fn itself), like rustc's def paths.
        let enclosing = crate::coroutine::closure_like_of(b, n).map_or(NONE, |anc| self.g(bi, anc));
        let slot = if enclosing == NONE { u32::MAX - bi as u32 } else { enclosing };
        let idx = {
            let e = self.closure_count.entry(slot).or_insert(0);
            *e += 1;
            *e - 1
        };
        let def = match self.closure_next.as_mut() {
            Some(next) => {
                *next += 1;
                *next - 1
            }
            None => self.w.defs.len() as u32 + NEXT_CLOSURE.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        };
        let path = {
            let prefix: &str = match self.closure_path.get(&enclosing) {
                Some(p) if enclosing != NONE => p.as_str(),
                _ => self.f.paths[owner as usize].as_str(),
            };
            format!("{prefix}::{{closure#{idx}}}")
        };
        self.closure_path.insert(g, path.clone());
        self.closure_g.insert(def, g);
        self.closures.push((def, path));
        let upvars = self.mentions_upvars(bi, n);
        self.cl_upvars.insert(def, upvars);
        let mut args = self.identity_args(owner);
        let mut l = vec![0u32];
        l.extend(ins);
        l.push(ret);
        let lid = self.s.tcx.intern_list(&l);
        let sig = self.mk(tk::FN_PTR, lid, 0);
        let unit = ty::UNIT;
        args.extend([marker.unwrap_or(ty::INT0), sig, unit]);
        let al = self.s.tcx.intern_list(&args);
        self.mk(tk::CLOSURE, def, al)
    }

    /// Whether the closure `n` names a local declared outside it (a path resolved to a binding before or after its
    /// node range).
    fn mentions_upvars(&self, bi: usize, n: u32) -> bool {
        let b = self.bodies[bi];
        let end = n + b.size[n as usize];
        (n + 1..end).any(|c| {
            let r = b.res[c as usize];
            res::class(r) == res::LOCAL && !(n..end).contains(&res::payload(r))
        })
    }

    pub fn closure_ret_var(&mut self, bi: usize, p: u32) -> u32 {
        let g = self.g(bi, p);
        match self.closure_ret.get(&g) {
            Some(&r) => r,
            None => {
                self.unsupported(bi, "closure");
                ty::ERROR
            }
        }
    }

    /// `closure as fn(..)`: the closure's signature is the pointer's. False when rustc rejects the coercion (E0308): a
    /// closure that captures (`upvars_mentioned`), a pointer of another ABI or C-variadic, or another number of inputs.
    pub fn closure_to_fn_ptr(&mut self, from: u32, to: u32) -> bool {
        use concorde_ty::consts::fnh;
        let e = self.ent(from);
        let a = self.list(e[2]);
        let (marker, sig) = (a[a.len() - 3], a[a.len() - 2]);
        let (ls, lt) = (self.list(self.ent(sig)[1]), self.list(self.ent(to)[1]));
        if ls.len() != lt.len() {
            return false;
        }
        for (x, y) in ls[1..].iter().zip(lt[1..].iter()) {
            self.unify(*x, *y);
        }
        let captures = self.cl_upvars.get(&e[1]).copied().unwrap_or(false);
        !captures && marker == ty::INT0 && lt[0] >> fnh::ABI_SHIFT == 0 && lt[0] & fnh::VARIADIC == 0
    }
}
