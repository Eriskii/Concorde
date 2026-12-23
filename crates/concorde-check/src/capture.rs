//! Closure capture analysis and closure kind inference (rustc `upvar.rs`, edition 2021+ disjoint captures), run after
//! the rounds on the final types: per closure, post-order (inner closures first), the use visitor collects `(place, kind)`
//! events; they are restricted (raw pointers, unions, arrays), optimized (shared-reference tails), the closure kind is
//! read off them (by value: `FnOnce`, mutable: `FnMut`), `move` / by-value / `Drop` adjustments are applied, and the
//! places are reduced to the minimal set (ancestors absorb descendants, kinds merge by maximum).

use crate::ast::{NONE, k};
use crate::capture_place::*;
use crate::capture_use::Vis;
use crate::cx::Chk;
use concorde_ty::consts::{UNSET, tk, ty};
use concorde_ty::solve_cpu::Status;

#[derive(Clone, Debug)]
pub struct Cap {
    pub place: Place,
    pub kind: u8,
}

#[derive(Clone, Debug, Default)]
pub struct ClosureInfo {
    /// 0 `Fn`, 1 `FnMut`, 2 `FnOnce`.
    pub kind: u8,
    pub caps: Vec<Cap>,
}

impl<'w> Chk<'w> {
    /// Kinds demanded by `Fn*` obligations whose self type is a closure: the most restrictive wins (`Fn` over `FnOnce`).
    fn expected_kinds(&mut self) {
        if self.closure_g.is_empty() {
            return;
        }
        let [afn, afn_mut, afn_once] = self.lang.async_fns;
        let traits = [self.lang.fn_, self.lang.fn_mut, self.lang.fn_once, afn, afn_mut, afn_once];
        for i in 0..self.pend.len() {
            let p = self.pend[i];
            if p.kind != crate::cx::pk::OBLIG {
                continue;
            }
            let Some(kd) = traits.iter().position(|&t| t == p.a).map(|x| x % 3) else { continue };
            let Some(&s) = self.list_ref(p.b).first() else { continue };
            let s = self.resolve(s);
            if self.kind(s) != tk::CLOSURE {
                continue;
            }
            let def = self.ent(s)[1];
            if let Some(&g) = self.closure_g.get(&def) {
                let kd = kd as u8;
                let node = self.pend_node(i);
                let req = self.cl_required.entry(g).or_insert((2, node));
                if kd < req.0 {
                    *req = (kd, node);
                }
                if !self.expected_kind_applies(g) {
                    continue;
                }
                let e = self.cl_expected.entry(g).or_insert(2);
                *e = (*e).min(kd);
            }
        }
    }

    /// rustc takes a closure's kind from the type expected at the closure expression. An `async` closure's is taken
    /// only from a call it is an argument of: `let c = async || ..; once(c)` keeps the kind its body gives (its
    /// `FnOnce` call then returns the by-move future, `{{call_once}}`). A closure that initializes a `let` without a
    /// type has nothing expected: `let mut c = |x| x + k; apply(&mut c)` (`F: FnMut`) keeps the kind its body gives
    /// (`Fn`, so it can become a `Box<dyn Fn>` afterwards; the bound's obligation on `c` only had to hold).
    fn expected_kind_applies(&self, g: u32) -> bool {
        let bi = self.body_of(g);
        let b = self.bodies[bi];
        let n = g - self.bi[bi].base;
        let mut c = n;
        let mut p = b.parent[n as usize];
        while p != NONE && b.kind[p as usize] == k::E_PAREN {
            c = p;
            p = b.parent[p as usize];
        }
        if p != NONE
            && b.kind[p as usize] == k::STMT_LET
            && b.fl(p) & k::F_HAS_TY == 0
            && b.last_kid(p) == Some(c)
        {
            return false;
        }
        if b.kind[n as usize] != k::E_CLOSURE || b.fl(n) & k::F_ASYNC == 0 {
            return true;
        }
        let p = b.parent[n as usize];
        p != NONE && matches!(b.kind[p as usize], k::E_CALL | k::E_METHOD) && b.first_kid(p) != Some(n)
    }

    pub fn analyze_captures(&mut self) {
        if !self.closures.is_empty() {
            self.expected_kinds();
        }
        for bi in 0..self.bodies.len() {
            if !self.bi[bi].has_closure_like || self.bi[bi].unsupported.is_some() {
                continue;
            }
            let b = self.bodies[bi];
            let mut cls: Vec<u32> = (0..b.len() as u32).filter(|&n| crate::coroutine::is_closure_like(b, n)).collect();
            cls.sort_by_key(|&n| (n + b.size[n as usize], std::cmp::Reverse(n)));
            for n in cls {
                self.analyze_closure(bi, n);
            }
        }
    }

    fn analyze_closure(&mut self, bi: usize, n: u32) {
        self.analyze_closure_with(bi, n, &[]);
        // A `FnOnce` `async` closure (it moves out of a capture, or an `AsyncFnOnce` bound wants it) is consumed by
        // its call: its future takes the closure's by-value captures it would borrow by value instead (rustc's
        // coroutine captures of a `FnOnce` coroutine-closure), so they live as long as the future.
        let b = self.bodies[bi];
        let g = self.bi[bi].base + n;
        if b.kind[n as usize] != k::E_CLOSURE || b.fl(n) & k::F_ASYNC == 0 || self.cl_info[&g].kind != 2 {
            return;
        }
        let Some(body) = b.last_kid(n).filter(|&c| crate::coroutine::is_closure_like(b, c)) else { return };
        let owned: Vec<Place> =
            self.cl_info[&g].caps.iter().filter(|c| c.kind == VALUE).map(|c| c.place.clone()).collect();
        if !owned.is_empty() {
            self.analyze_closure_with(bi, body, &owned);
        }
    }

    /// `analyze_closure`; a use of a place inside one of `owned` (not through a dereference after it) is by value.
    fn analyze_closure_with(&mut self, bi: usize, n: u32, owned: &[Place]) {
        let b = self.bodies[bi];
        let kids = b.kid_list(n);
        let body = match kids.last() {
            Some(&x) => x,
            None if b.kind[n as usize] == k::E_BLOCK => n,
            None => return,
        };
        let (lo, hi) = (n, n + b.size[n as usize]);
        let evs = {
            let mut v = Vis { c: self, bi, b, lo, hi, evs: vec![] };
            if b.kind[n as usize] == k::E_BLOCK {
                // An `async` / `gen` block: its statements and tail are the body.
                v.block(n);
            } else {
                v.consume(body);
            }
            v.evs
        };
        let mut evs = evs;
        // The body of an `async fn` / `gen fn` moves every parameter in, used or not (rustc's `let p = p;`).
        if let Some(owner) = crate::coroutine::params_owner(b, n) {
            // First: the captures are the parameters, in order.
            let (moves, inner) = self.param_moves(bi, owner);
            evs.retain(|(p, _)| !inner.contains(&p.var));
            evs.splice(0..0, moves);
        }
        // A `use ||` closure captures as a `move` one does (rustc's `adjust_for_use_closure`: by value, truncated at
        // the first deref); lowering clones the `UseCloned` captures instead of moving them.
        let mut info = self.finish_closure(bi, b.fl(n) & (k::F_MOVE | k::F_CL_USE) != 0, evs, owned);
        let g = self.bi[bi].base + n;
        if b.kind[n as usize] == k::E_CLOSURE
            && b.fl(n) & k::F_ASYNC == 0
            && let Some(&(req_kind, err_node)) = self.cl_required.get(&g)
            && info.kind > req_kind
            && !self.errs.iter().any(|e| e.body == bi as u32)
            && info.caps.iter().all(|c| {
                let t = c.place.ty();
                t != 0
                    && t != UNSET
                    && self.s.tcx.arg_flags(t) & (concorde_ty::consts::tf::HAS_ERROR | concorde_ty::consts::tf::HAS_INFER)
                        == 0
            })
        {
            const KIND_NAME: [&str; 3] = ["Fn", "FnMut", "FnOnce"];
            let msg = format!(
                "expected a closure that implements the `{}` trait, but this closure only implements `{}`",
                KIND_NAME[req_kind as usize],
                KIND_NAME[info.kind as usize],
            );
            let at = if err_node != NONE && err_node != UNSET { err_node } else { g };
            self.user_err(bi, crate::errors::ek::CLOSURE_KIND, at, msg);
        }
        if let Some(&e) = self.cl_expected.get(&g) {
            info.kind = e;
        }
        self.cl_info.insert(g, info);
    }

    /// A by-value use of every parameter of the fn (`coroutine::async_param_whole`: the parameter itself, else its
    /// binding), and the bindings of the parameters moved in whole (bound inside the future: not captures).
    fn param_moves(&mut self, bi: usize, owner: u32) -> (Vec<(Place, u8)>, Vec<u32>) {
        let b = self.bodies[bi];
        let params: Vec<u32> = if owner == 0 {
            b.first_of(0, k::PARAMS).map(|ps| b.kids(ps)).unwrap_or_default()
        } else {
            b.kids(owner).into_iter().filter(|&c| b.kind[c as usize] == k::PARAM).collect()
        };
        let (mut out, mut inner) = (vec![], vec![]);
        for c in params {
            let ty_of = |s: &mut Self, n: u32| {
                let t = s.ty[(s.bi[bi].base + n) as usize];
                if t == UNSET { ty::ERROR } else { s.resolve(t) }
            };
            let (var, name) = if b.kind[c as usize] == k::SELF_PARAM {
                (c, concorde_lex::sym::KW_SELF_LOWER)
            } else if crate::coroutine::async_param_whole(b, c) {
                inner.extend((c + 1..b.end(c)).filter(|&x| b.kind[x as usize] == k::PAT_IDENT));
                (c, NONE)
            } else {
                match b.children(c).find(|&x| b.kind[x as usize] == k::PAT_IDENT) {
                    Some(p) => (p, b.payload[p as usize]),
                    None => continue,
                }
            };
            let t = ty_of(self, var);
            out.push((Place { var, name, base_ty: t, projs: vec![] }, VALUE));
        }
        (out, inner)
    }

    fn truncate_place(&self, p: &mut Place, kd: &mut u8, len: usize) {
        p.truncate(len, kd, &|t| self.kind(t) == tk::REF_MUT);
    }

    /// `restrict_capture_precision`: raw pointers, unions, indexing.
    fn restrict(&self, p: &mut Place, kd: &mut u8) {
        if self.is_raw(p.base_ty) || self.is_union(p.base_ty) {
            self.truncate_place(p, kd, 0);
        }
        for i in 0..p.projs.len() {
            let t = p.projs[i].ty;
            if self.is_raw(t) || self.is_union(t) {
                self.truncate_place(p, kd, i + 1);
                break;
            }
        }
        if let Some(i) = p.projs.iter().position(|x| matches!(x.k, PK::Index | PK::Subslice)) {
            self.truncate_place(p, kd, i);
        }
    }

    /// `truncate_capture_for_optimization`: fields read through a shared reference need no precision.
    fn optimize(&self, p: &mut Place, kd: &mut u8) {
        if let Some(i) = p.projs.iter().rposition(|x| x.k == PK::Deref)
            && self.kind(p.ty_before(i)) == tk::REF
        {
            self.truncate_place(p, kd, i + 1);
        }
    }

    fn finish_closure(&mut self, bi: usize, is_move: bool, evs: Vec<(Place, u8)>, owned: &[Place]) -> ClosureInfo {
        let mut kind = 0u8;
        let mut processed: Vec<(Place, u8)> = vec![];
        // Before 2021 a closure captures whole variables (rustc's `enable_precise_capture`): every place is
        // truncated to its variable, after the adjustments below.
        let precise = self.edition(bi) >= 2021;
        for (mut pl, mut kd) in evs {
            self.restrict(&mut pl, &mut kd);
            self.optimize(&mut pl, &mut kd);
            kind = kind.max(match kd {
                VALUE => 2,
                MUT | UNIQUE => 1,
                _ => 0,
            });
            let first_deref = pl.projs.iter().position(|x| x.k == PK::Deref);
            let moved = is_move
                || owned
                    .iter()
                    .any(|q| q.is_prefix_of(&pl) && !pl.projs[q.projs.len()..].iter().any(|x| x.k == PK::Deref));
            if moved || kd == VALUE {
                if let Some(i) = first_deref {
                    self.truncate_place(&mut pl, &mut kd, i);
                }
                if moved {
                    kd = VALUE;
                }
            }
            if kd == VALUE && !self.is_copy(bi, pl.ty()) {
                for i in 0..pl.projs.len() {
                    let t = pl.ty_before(i);
                    if self.has_drop_impl(bi, t) {
                        self.truncate_place(&mut pl, &mut kd, i);
                        break;
                    }
                }
            }
            if !precise {
                self.truncate_place(&mut pl, &mut kd, 0);
            }
            match processed.iter_mut().find(|e| e.0.same(&pl)) {
                Some(e) => e.1 = e.1.max(kd),
                None => processed.push((pl, kd)),
            }
        }
        let mut roots: Vec<(u32, Vec<(Place, u8)>)> = vec![];
        for (pl, kd) in processed {
            let ri = match roots.iter().position(|r| r.0 == pl.var) {
                Some(i) => i,
                None => {
                    roots.push((pl.var, vec![]));
                    roots.len() - 1
                }
            };
            let list = &mut roots[ri].1;
            let mut kd2 = kd;
            let before = list.len();
            let mut_ref = |t: u32| self.kind(t) == tk::REF_MUT;
            // A descendant absorbed into its ancestor is truncated to it first (a `&mut` dereference turns mutable unique).
            list.retain(|(p2, k2)| {
                let desc = pl.is_prefix_of(p2) && pl.projs.len() < p2.projs.len();
                if desc {
                    let (mut q, mut kk) = (p2.clone(), *k2);
                    q.truncate(pl.projs.len(), &mut kk, &mut_ref);
                    kd2 = kd2.max(kk);
                }
                !desc
            });
            if list.len() == before
                && let Some(e) = list.iter_mut().find(|(p2, _)| p2.is_prefix_of(&pl))
            {
                let (mut q, mut kk) = (pl.clone(), kd);
                q.truncate(e.0.projs.len(), &mut kk, &mut_ref);
                e.1 = e.1.max(kk);
                continue;
            }
            list.push((pl, kd2));
        }
        let mut caps = vec![];
        for (_, mut list) in roots {
            list.sort_by(|a, b| {
                for (x, y) in a.0.projs.iter().zip(b.0.projs.iter()) {
                    if let (PK::Field(i, _), PK::Field(j, _)) = (x.k, y.k)
                        && i != j
                    {
                        return i.cmp(&j);
                    }
                }
                std::cmp::Ordering::Equal
            });
            caps.extend(list.into_iter().map(|(place, kind)| Cap { place, kind }));
        }
        ClosureInfo { kind, caps }
    }

    /// Kind of the closure type `t` if its body has been analyzed.
    pub fn closure_kind_of(&self, t: u32) -> Option<u8> {
        let def = self.ent(t)[1];
        let g = self.closure_g.get(&def)?;
        self.cl_info.get(g).map(|i| i.kind)
    }

    /// Which `Fn*` trait a call of a value of type `t` resolves to (0 `Fn`, 1 `FnMut`, 2 `FnOnce`).
    pub fn call_trait_kind(&mut self, bi: usize, t: u32, args: &[u32]) -> u8 {
        let vars: Vec<u32> = args.iter().map(|_| self.fresh()).collect();
        let tup = self.tuple(&vars);
        self.set_body_krate(bi);
        let env = self.bi[bi].env;
        let [afn, afn_mut, afn_once] = self.lang.async_fns;
        for (i, tr) in [
            (0, self.lang.fn_), (1, self.lang.fn_mut), (2, self.lang.fn_once),
            (0, afn), (1, afn_mut), (2, afn_once),
        ] {
            if tr != NONE && matches!(self.s.eval(tr, &[t, tup], env).ans.status, Status::Ok | Status::Ambig) {
                return i;
            }
        }
        2
    }
}
