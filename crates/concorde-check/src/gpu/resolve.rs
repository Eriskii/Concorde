//! Typed results on the GPU (`docs/TYPES.md`, "Status of the approved GPU steps", item 2): at a chunk's end every node
//! type is resolved under the final variable table (`Chk::typed`). The kernel `chk_resolve` (one thread per node) does
//! the part of `Tcx::resolve` that needs no interning: it follows the variable chain (at most `CHAIN` links, the CPU shortcut's
//! bound) and stops at a type without variables or at an unbound variable. Everything else is `UNSET` and goes to the
//! CPU path: a chain that ends in a type with variables inside (a fold, which may intern), a projection (normalized by
//! the solver), the never type of an expression node (`never_to`), an out-of-range read. Read-only: no type is made,
//! no table is written but the node's own output words.
//!
//! `resolve_node` below is the kernel in Rust (rule 0), word for word; `check_resolve.metal` must equal it.

use super::driver::Record;
use concorde_ty::consts::{CONST_TAG, UNSET, tf, tk};
use std::sync::atomic::{AtomicU64, Ordering};

/// Links of a variable chain followed at most (`Tcx::resolve` takes its shortcut within as many).
pub const CHAIN: u32 = 64;

pub const KERNEL: &str = "chk_resolve";

/// Mirrors `struct RGlob` in `check_resolve.metal`: which chunk descriptor of the slot a dispatch resolves.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct RGlob {
    pub(crate) chunk: u32,
    pub(crate) n_base: u32,
}

/// The tables one chunk's resolution reads: the base interner, the worker's delta, the chunk's final variables.
#[derive(Clone, Copy)]
pub struct View<'a> {
    pub eb: &'a [[u32; 4]],
    pub ed: &'a [[u32; 4]],
    pub ivar: &'a [u32],
}

impl View<'_> {
    /// The entry of type `t`; `None` when `t` is out of range (the kernel's `bad`).
    fn ent(&self, t: u32) -> Option<[u32; 4]> {
        if t == UNSET || t == 0 || t & CONST_TAG != 0 {
            return Some([0; 4]);
        }
        let t = t as usize;
        if t < self.eb.len() { Some(self.eb[t]) } else { self.ed.get(t - self.eb.len()).copied() }
    }
}

/// The resolved type of node type `t`, or `UNSET` for the CPU path. `expr`: `t` is an expression's type (whose never
/// type the CPU may replace through `never_to`), not a pattern's expected type.
pub fn resolve_node(v: &View, t: u32, expr: bool) -> u32 {
    if t == UNSET || t & CONST_TAG != 0 {
        return UNSET;
    }
    let Some(e) = v.ent(t) else { return UNSET };
    let mut x = t;
    if e[3] & tf::HAS_INFER != 0 {
        let mut unbound = false;
        let mut cur = e;
        for _ in 0..CHAIN {
            if cur[0] != tk::INFER {
                break;
            }
            let b = v.ivar.get(cur[1] as usize).copied().unwrap_or(UNSET);
            if b == UNSET {
                unbound = true;
                break;
            }
            x = b;
            match v.ent(x) {
                Some(n) => cur = n,
                None => return UNSET,
            }
        }
        // A const has no entry of its own (its flags are the list's): not decided here.
        if x & CONST_TAG != 0 || !(unbound || (x != t && cur[3] & tf::HAS_INFER == 0)) {
            return UNSET;
        }
    }
    let Some(f) = v.ent(x) else { return UNSET };
    if (expr && f[0] == tk::NEVER) || f[3] & tf::HAS_PROJ != 0 {
        return UNSET;
    }
    x
}

/// `resolve_node` over a chunk's node types and pattern types (`out_ty[g]`, `out_pe[g]`).
pub fn resolve_chunk(v: &View, ty: &[u32], pexp: &[u32], out_ty: &mut [u32], out_pe: &mut [u32]) {
    for g in 0..ty.len() {
        out_ty[g] = resolve_node(v, ty[g], true);
        out_pe[g] = resolve_node(v, pexp[g], false);
    }
}

/// A finished chunk's node types as the GPU resolved them (`UNSET`: the CPU path), indexed like `Chk::ty`.
pub struct Pre<'a> {
    pub ty: &'a [u32],
    pub pexp: &'a [u32],
}

/// Counts a chunk's GPU resolutions into `rec.resolve` (`[decided, CPU path, differing from the twin]`); with `verify`
/// the twin recomputes every node from the tables the GPU read.
pub fn tally(rec: &mut Record, v: &View, ty: &[u32], pexp: &[u32], pre: &Pre, verify: bool) {
    for (&r, &t) in pre.ty.iter().zip(ty).chain(pre.pexp.iter().zip(pexp)) {
        if t != UNSET {
            rec.resolve[(r == UNSET) as usize] += 1;
        }
    }
    if verify {
        for g in 0..ty.len() {
            rec.resolve[2] += (resolve_node(v, ty[g], true) != pre.ty[g]) as u64;
            rec.resolve[2] += (resolve_node(v, pexp[g], false) != pre.pexp[g]) as u64;
        }
    }
}

/// Node types `resolve_node` decided differently from the CPU path (`ECHK_RESOLVE=1`), and how many were compared.
pub static MISMATCH: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// With `ECHK_RESOLVE=1`: `cpu` is the CPU path's answer for a node whose precomputed one was `pre`.
pub fn check(pre: Option<u32>, cpu: u32) {
    if let Some(x) = pre.filter(|&x| x != UNSET) {
        MISMATCH[1].fetch_add(1, Ordering::Relaxed);
        if x != cpu {
            MISMATCH[0].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// The twin's answers for a chunk checked on the CPU, every type in `ents` (`ECHK_RESOLVE_TWIN=1`).
pub fn twin_pre(ents: &[[u32; 4]], ivar: &[u32], ty: &[u32], pexp: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let n = ty.len().min(pexp.len());
    let (mut a, mut b) = (vec![UNSET; n], vec![UNSET; n]);
    resolve_chunk(&View { eb: ents, ed: &[], ivar }, &ty[..n], &pexp[..n], &mut a, &mut b);
    (a, b)
}
