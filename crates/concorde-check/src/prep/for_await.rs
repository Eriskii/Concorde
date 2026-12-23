//! `for await pat in head body` (async_for_loop), flattened as rustc lowers it (`-Zunpretty=hir`): the async iterator
//! stays in place in the coroutine and every step awaits its `poll_next`,
//!
//! ```text
//! match IntoAsyncIterator::into_async_iter(head) {
//!     mut iter => ['label:] loop {
//!         match poll_fn(|cx| AsyncIterator::poll_next(Pin::new_unchecked(&mut iter), cx)).await {
//!             None => break,
//!             Some(pat) => body,
//!         }
//!     }
//! }
//! ```
//!
//! (rustc awaits `poll_next` itself; `poll_fn` around it polls it the same way, so the existing `.await`, closures and
//! coroutines carry it). Flattening has no defs: the paths it makes hold a placeholder (`wk`), which `resolve`
//! replaces once the facts are known (`resolve_flat`).

use super::flatten::Flattener;
use crate::ast::{Body, NONE, k};
use crate::facts::Facts;
use concorde_resolve::consts::{dk, res};
use concorde_ty::solve_cpu::World;
use concorde_ty::solve_cpu::world::NS_VALUE;

/// The defs the desugaring names, by placeholder code.
const WK_INTO_ASYNC_ITER: u32 = 0;
const WK_POLL_FN: u32 = 1;
const WK_POLL_NEXT: u32 = 2;
const WK_NEW_UNCHECKED: u32 = 3;
const WK_NONE: u32 = 4;
const WK_SOME: u32 = 5;
const WK_FROM_YEET: u32 = 6;
pub const N_WK: usize = 7;

/// A placeholder resolution: `ERR` with a payload no resolver makes.
const WK_BASE: u32 = 0x0FFF_FF00;

fn placeholder(code: u32) -> u32 {
    res::make(res::ERR, WK_BASE + code)
}

impl Flattener<'_> {
    /// A path node (`kind`: `E_PATH` or `PAT_PATH`) under `parent` resolving to `r`, with one segment.
    fn synth_path(&mut self, kind: u16, r: u32, parent: u32, sp: [u32; 2]) -> u32 {
        let p = self.b.push(kind, 0, NONE, parent, sp);
        self.b.res[p as usize] = r;
        self.b.push(k::PATH_SEG, 0, NONE, p, sp);
        self.b.size[p as usize] = 2;
        p
    }

    fn close(&mut self, n: u32) {
        self.b.size[n as usize] = self.b.len() as u32 - n;
    }

    /// Emits the `for await` loop `i` under `parent` (module comment).
    pub(super) fn for_await(&mut self, i: usize, parent: u32) {
        let a = self.arena();
        let sp = self.span_of(i);
        let kids: Vec<usize> = a.children(i).filter(|&c| a.kind(c) != k::ATTR).collect();
        let labeled = a.flags(i) & k::F_LABEL != 0;
        let rest = if labeled { &kids[1..] } else { &kids[..] };
        let (Some(&pat), Some(&head), Some(&body)) = (rest.first(), rest.get(1), rest.get(2)) else {
            self.b.n_unexpanded += 1;
            return;
        };
        let self_sym = concorde_lex::sym::KW_SELF_LOWER;
        let m = self.b.push(k::E_MATCH, 0, NONE, parent, sp);
        let c = self.b.push(k::E_CALL, 0, NONE, m, sp);
        self.synth_path(k::E_PATH, placeholder(WK_INTO_ASYNC_ITER), c, sp);
        self.emit(head, c);
        self.close(c);
        let arm = self.b.push(k::ARM, 0, NONE, m, sp);
        let it = self.b.push(k::PAT_IDENT, k::F_PAT_MUT, self_sym, arm, sp);
        let lp = self.b.push(k::E_LOOP, if labeled { k::F_LABEL } else { 0 }, NONE, arm, sp);
        if labeled {
            self.emit(kids[0], lp);
        }
        let lb = self.b.push(k::E_BLOCK, 0, NONE, lp, sp);
        let st = self.b.push(k::STMT_EXPR, 0, NONE, lb, sp);
        let m2 = self.b.push(k::E_MATCH, 0, NONE, st, sp);
        let aw = self.b.push(k::E_AWAIT, 0, NONE, m2, sp);
        let c2 = self.b.push(k::E_CALL, 0, NONE, aw, sp);
        self.synth_path(k::E_PATH, placeholder(WK_POLL_FN), c2, sp);
        let cl = self.b.push(k::E_CLOSURE, 0, NONE, c2, sp);
        let prm = self.b.push(k::PARAM, 0, NONE, cl, sp);
        let cx = self.b.push(k::PAT_IDENT, 0, self_sym, prm, sp);
        self.close(prm);
        let c3 = self.b.push(k::E_CALL, 0, NONE, cl, sp);
        self.synth_path(k::E_PATH, placeholder(WK_POLL_NEXT), c3, sp);
        let c4 = self.b.push(k::E_CALL, 0, NONE, c3, sp);
        self.synth_path(k::E_PATH, placeholder(WK_NEW_UNCHECKED), c4, sp);
        let r = self.b.push(k::E_REF, k::F_REF_MUT, NONE, c4, sp);
        self.synth_path(k::E_PATH, res::make(res::LOCAL, it), r, sp);
        self.close(r);
        self.close(c4);
        self.synth_path(k::E_PATH, res::make(res::LOCAL, cx), c3, sp);
        for n in [c3, cl, c2, aw] {
            self.close(n);
        }
        let a1 = self.b.push(k::ARM, 0, NONE, m2, sp);
        self.synth_path(k::PAT_PATH, placeholder(WK_NONE), a1, sp);
        self.b.push(k::E_BREAK, 0, NONE, a1, sp);
        self.close(a1);
        let a2 = self.b.push(k::ARM, 0, NONE, m2, sp);
        let ts = self.b.push(k::PAT_TUPLE_STRUCT, 0, NONE, a2, sp);
        self.synth_path(k::PAT_PATH, placeholder(WK_SOME), ts, sp);
        self.emit(pat, ts);
        self.close(ts);
        self.emit(body, a2);
        for n in [a2, m2, st, lb, lp, arm, m] {
            self.close(n);
        }
        self.b.wk = true;
    }
}

impl Flattener<'_> {
    /// Emits `do yeet [value]` (node `i`) under `parent` as `return core::ops::try_trait::from_yeet(value)` tagged
    /// with `F_TRY` so `gen_jump` targets the innermost `try { ... }` block if inside one (else the closure/fn return),
    /// with `()` for a missing value (`from_yeet` is `FromResidual::from_residual(Yeet(value))`).
    pub(super) fn yeet(&mut self, i: usize, parent: u32) {
        let a = self.arena();
        let sp = self.span_of(i);
        let value = a.children(i).find(|&c| a.kind(c) != k::ATTR);
        let r = self.b.push(k::E_RETURN, k::F_HAS_VALUE | k::F_TRY, NONE, parent, sp);
        let c = self.b.push(k::E_CALL, 0, NONE, r, sp);
        self.synth_path(k::E_PATH, placeholder(WK_FROM_YEET), c, sp);
        match value {
            Some(v) => self.emit(v, c),
            None => {
                self.b.push(k::E_TUPLE, 0, NONE, c, sp);
            }
        }
        self.close(c);
        self.close(r);
        self.b.wk = true;
    }
}

/// The defs of the placeholders (`NONE` where missing), found once per batch that has a `for await` or `do yeet`.
pub fn defs(f: &Facts, w: &World) -> [u32; N_WK] {
    let d = f.lookups_many(&[
        "core::async_iter::async_iter::IntoAsyncIterator::into_async_iter",
        "core::future::poll_fn::poll_fn",
        "core::async_iter::async_iter::AsyncIterator::poll_next",
        "core::option::Option::None",
        "core::option::Option::Some",
        "core::ops::try_trait::from_yeet",
        "core::pin::Pin",
    ]);
    let mut out = [NONE; N_WK];
    out[WK_INTO_ASYNC_ITER as usize] = d[0];
    out[WK_POLL_FN as usize] = d[1];
    out[WK_POLL_NEXT as usize] = d[2];
    out[WK_NONE as usize] = d[3];
    out[WK_SOME as usize] = d[4];
    out[WK_FROM_YEET as usize] = d[5];
    // `Pin::new_unchecked`, an inherent method: the item of that name of an inherent impl of `Pin`.
    let pin = d[6];
    let name = f.syms.iter().position(|s| s == "new_unchecked").map_or(NONE, |s| s as u32);
    if pin != NONE && name != NONE {
        let pin_simp = (14 << 24) | (pin & 0xFF_FFFF);
        if let Some(impls) = f.inherent.get(&pin_simp) {
            for &ii in impls {
                let im = w.impls[ii as usize];
                if im.def != NONE
                    && let Some(&m) = w.assoc.get(&(im.def, NS_VALUE | name))
                    && w.kind(m) == dk::ASSOC_FN
                {
                    out[WK_NEW_UNCHECKED as usize] = m;
                    break;
                }
            }
        }
    }
    out
}

/// Replaces the placeholders of `b` by the defs `wk` names.
pub fn resolve(b: &mut Body, wk: &[u32; N_WK]) {
    for r in b.res.iter_mut() {
        if res::class(*r) == res::ERR && res::payload(*r) >= WK_BASE && res::payload(*r) < WK_BASE + N_WK as u32 {
            let d = wk[(res::payload(*r) - WK_BASE) as usize];
            if d != NONE {
                *r = res::make(res::DEF, d);
            }
        }
    }
}
