//! Coroutines (`concorde_ty::consts::coro`): `#[coroutine]` closures with `yield`, `async` blocks (and `async fn`
//! bodies, which are `async move` blocks), `gen` blocks, and `.await`. A coroutine is a closure type whose kind argument
//! is the marker `(UINT0 + flavor, yield)` and whose signature is `fn(resume) -> return`; captures are analyzed as for
//! closures. Inside one, `yield v` coerces `v` to the yield type and has the resume type, and `return` / the body's value
//! go to the return type.

use crate::ast::{Body, NONE, k};
use crate::cx::{Chk, Pending, pk};
use concorde_ty::consts::{coro, ty};

/// What the rounds need of a coroutine: its flavor, resume and yield types (the return type is `closure_ret`).
#[derive(Clone, Copy, Debug)]
pub struct CoroCk {
    pub flavor: u32,
    pub resume: u32,
    pub yield_: u32,
}

/// A closure, or an `async` / `gen` block (each is a closure-like def with captures of its own).
pub fn is_closure_like(b: &Body, n: u32) -> bool {
    match b.kind[n as usize] {
        k::E_CLOSURE => true,
        k::E_BLOCK => b.fl(n) & (k::F_ASYNC | k::F_GEN) != 0,
        _ => false,
    }
}

/// The nearest closure-like node strictly enclosing `n`.
pub fn closure_like_of(b: &Body, n: u32) -> Option<u32> {
    let mut p = b.parent[n as usize];
    while p != NONE {
        if is_closure_like(b, p) {
            return Some(p);
        }
        p = b.parent[p as usize];
    }
    None
}

/// Whether the closure `n` has a `yield` of its own (not one of a nested closure or block): it is a coroutine.
pub fn has_own_yield(b: &Body, n: u32) -> bool {
    (n + 1..b.end(n)).any(|x| b.kind[x as usize] == k::E_YIELD && closure_like_of(b, x) == Some(n))
}

/// The node whose parameters coroutine block `n` moves in: 0 for the body of an `async fn` (`gen fn`), the closure for
/// the body of an `async` closure; `None` for another block.
pub fn params_owner(b: &Body, n: u32) -> Option<u32> {
    if b.kind[n as usize] != k::E_BLOCK || !is_closure_like(b, n) {
        return None;
    }
    let p = b.parent[n as usize];
    match p {
        0 if b.kind[0] == k::FN => Some(0),
        NONE => None,
        _ if b.kind[p as usize] == k::E_CLOSURE && b.fl(p) & k::F_ASYNC != 0 => Some(p),
        _ => None,
    }
}

/// Whether parameter `param` (a `PARAM` node) of an `async fn` is moved into the future whole and its pattern bound
/// there (rustc's `let __arg = __arg; let <pat> = __arg;`): any pattern but a plain by-value binding (`_`, `ref x`,
/// tuples, `x @ ..`). A plain binding is captured as itself (`let x = x;`).
pub fn async_param_whole(b: &Body, param: u32) -> bool {
    let Some(pat) = b.children(param).find(|&c| crate::cx::is_pat_kind(b.kind[c as usize])) else { return false };
    !(b.kind[pat as usize] == k::PAT_IDENT
        && b.fl(pat) & (k::F_PAT_REF | k::F_HAS_SUB) == 0
        && b.res[pat as usize] == 0)
}

impl Chk<'_> {
    /// Records coroutine node `g` (global) and returns its marker kind argument `(UINT0 + flavor, yield)`; the yield
    /// type is a fresh variable, `()` for `async`.
    pub fn coro_marker(&mut self, g: u32, flavor: u32, resume: u32) -> u32 {
        let y = if flavor == coro::ASYNC { ty::UNIT } else { self.fresh() };
        self.coro.insert(g, CoroCk { flavor, resume, yield_: y });
        self.tuple(&[ty::UINT0 + flavor, y])
    }

    /// The flavor of an `async` / `gen` block, `None` for another block.
    pub fn coro_block_flavor(b: &Body, n: u32) -> Option<u32> {
        let f = b.fl(n);
        match (f & k::F_ASYNC != 0, f & k::F_GEN != 0) {
            (true, true) => Some(coro::ASYNC_GEN),
            (true, false) => Some(coro::ASYNC),
            (false, true) => Some(coro::GEN),
            _ => None,
        }
    }

    /// An `async` / `gen` block: the node has the coroutine type, the block's own value (tail, or `()` / `!`) goes to
    /// the return type `value`. Returns `value` for `gen_block`, which types the statements and the tail.
    pub fn gen_coro_block(&mut self, bi: usize, n: u32, flavor: u32) -> u32 {
        let g = self.g(bi, n);
        let t = self.ty[g as usize];
        let resume = match flavor {
            coro::ASYNC | coro::ASYNC_GEN => {
                let d = self.f.lookup("core::future::ResumeTy");
                if d == u32::MAX {
                    self.unsupported(bi, "async without core::future::ResumeTy");
                    ty::ERROR
                } else {
                    self.adt(d, &[])
                }
            }
            _ => ty::UNIT,
        };
        let value = self.fresh();
        if flavor == coro::GEN {
            self.unify(value, ty::UNIT);
        }
        if flavor == coro::ASYNC_GEN {
            self.unsupported(bi, "async gen block");
        }
        self.closure_ret.insert(g, value);
        let marker = self.coro_marker(g, flavor, resume);
        let ct = self.closure_ty(bi, n, vec![resume], value, Some(marker));
        self.unify(t, ct);
        value
    }

    /// The block value of coroutine block `n` coerces to its return type `value` (waiting for it in the first phase,
    /// like a closure body's).
    pub fn coro_block_tail(&mut self, bi: usize, e: u32, value: u32) {
        let ge = self.g(bi, e);
        let et = self.ty[ge as usize];
        self.push(Pending { kind: pk::COERCE, body: bi as u32, node: ge, a: et, b: value, c: 1, seen: 0, alive: true });
        self.stats.created[pk::COERCE as usize] += 1;
    }

    /// `yield v`: `v` (or `()`) coerces to the enclosing coroutine's yield type; the expression has its resume type.
    pub fn gen_yield(&mut self, bi: usize, n: u32) {
        let b = self.bodies[bi];
        let t = self.ty[self.g(bi, n) as usize];
        let info = closure_like_of(b, n).and_then(|c| self.coro.get(&self.g(bi, c)).copied());
        let Some(info) = info else {
            return self.unsupported(bi, "yield outside a coroutine");
        };
        match b.kids(n).into_iter().find(|&c| b.kind[c as usize] != k::LIFETIME) {
            Some(v) => {
                let gv = self.g(bi, v);
                let vt = self.ty[gv as usize];
                self.coerce_site(bi, gv, vt, info.yield_);
            }
            None => self.unify(info.yield_, ty::UNIT),
        }
        self.unify(t, info.resume);
    }

    /// `e.await`: `<<E as IntoFuture>::IntoFuture as Future>::Output`.
    pub fn gen_await(&mut self, bi: usize, n: u32) {
        let b = self.bodies[bi];
        let t = self.ty[self.g(bi, n) as usize];
        let in_async = closure_like_of(b, n)
            .and_then(|c| self.coro.get(&self.g(bi, c)).copied())
            .is_some_and(|c| c.flavor == coro::ASYNC || c.flavor == coro::ASYNC_GEN);
        if !in_async {
            return self.unsupported(bi, "await outside an async block");
        }
        let (into_fut, output) = (
            self.f.lookup("core::future::into_future::IntoFuture::IntoFuture"),
            self.f.lookup("core::future::future::Future::Output"),
        );
        if into_fut == u32::MAX || output == u32::MAX {
            return self.unsupported(bi, "await without IntoFuture / Future");
        }
        let Some(&e) = b.kids(n).first() else { return self.unsupported(bi, "await shape") };
        let et = self.ty[self.g(bi, e) as usize];
        let fut = self.fresh();
        let a = self.mk_alias(into_fut, &[et]);
        self.push_proj(bi, a, fut);
        let o = self.mk_alias(output, &[fut]);
        self.push_proj(bi, o, t);
    }
}
