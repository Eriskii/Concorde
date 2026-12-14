//! The walk from a typed body to its points (`ir.rs`): expressions in evaluation order with their adjustments,
//! places, borrows (loans), copies and moves, values carrying loans and the flow between them, scopes, control flow.
//!
//! The walk follows rustc's MIR building where it matters to borrow checking: two-phase borrows for autoref'd method
//! receivers and overloaded compound assignment, unreachable code left out, a block's locals dead at its end, the
//! return place and the parameters live to the end. Closure and async block bodies are not walked (their captures
//! are borrows and moves at the closure); a construct the walk does not follow gives up on the body (no errors).

use crate::Cx;
use crate::ir::*;
use crate::sig::{ALL, INNER, TOP};
use crate::tyq::Copyness;
use concorde_check::ast::k;
use concorde_check::typed::TypedBody;
use concorde_resolve::consts::dk;
use concorde_ty::consts::tk;
use concorde_ty::solve_cpu::World;
use concorde_ty::solve_cpu::goal::Clause;
use concorde_ty::solve_cpu::tcx::FxMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Small inline-up-to-8 `u32` list (zero heap allocation for typical calls, blocks, match arms, patterns).
#[derive(Default)]
pub(crate) struct SmallU32 {
    n: u32,
    inline: [u32; 8],
    more: Vec<u32>,
}

impl SmallU32 {
    #[inline]
    pub fn push(&mut self, x: u32) {
        let n = self.n as usize;
        if n < 8 {
            self.inline[n] = x;
        } else {
            if n == 8 {
                self.more.reserve(16);
                self.more.extend_from_slice(&self.inline);
            }
            self.more.push(x);
        }
        self.n += 1;
    }
    #[inline]
    pub fn as_slice(&self) -> &[u32] {
        let n = self.n as usize;
        if n <= 8 { &self.inline[..n] } else { &self.more }
    }
}

impl std::ops::Deref for SmallU32 {
    type Target = [u32];
    #[inline]
    fn deref(&self) -> &[u32] {
        self.as_slice()
    }
}

/// Inline loan source slots for a place (at most 2 per bucket; zero heap allocation).
#[derive(Clone, Copy)]
pub(crate) struct Slots {
    pub top: [u32; 2],
    pub n_top: u8,
    pub inner: [u32; 2],
    pub n_inner: u8,
}

impl Slots {
    #[inline]
    pub fn tops(&self) -> &[u32] {
        &self.top[..self.n_top as usize]
    }
    #[inline]
    pub fn inners(&self) -> &[u32] {
        &self.inner[..self.n_inner as usize]
    }
}

/// Lock-free per-build cache shared across all borrowck workers on the same `Tcx` snapshot.
///
/// Packs `carries` (bits `0..2`) and parameter-free `is_copy` (bits `2..4`) into `type_bits` (`AtomicU8` per type),
/// `self_ref` (bits `0..2`) and `#[rustc_promotable]` (bits `2..4`) into `def_bits` (`AtomicU8` per def), and
/// 64-stripe shared callee signatures `sigs`, cutting per-worker parsing and page faults across threads.
pub struct SharedCache {
    ents_ptr: usize,
    ents_len: usize,
    world_ptr: usize,
    defs_len: usize,
    ar_ptr: usize,
    boxed: u32,
    type_bits: Box<[AtomicU8]>,
    def_bits: Box<[AtomicU8]>,
    sigs: [Mutex<FxMap<u32, Arc<crate::sig::Sig>>>; 64],
    all_drop_adts: OnceLock<FxMap<u32, ()>>,
    unsafe_cell: OnceLock<Option<u32>>,
    sym_promotable: OnceLock<Option<u32>>,
}

static SHARED_CACHE: Mutex<Option<Arc<SharedCache>>> = Mutex::new(None);

fn zeroed_atomics(len: usize) -> Box<[AtomicU8]> {
    const { assert!(std::mem::size_of::<AtomicU8>() == 1 && std::mem::align_of::<AtomicU8>() == 1) };
    let raw = Box::into_raw(vec![0u8; len].into_boxed_slice());
    // SAFETY: `AtomicU8` has identical size (1), alignment (1), and bit representation (`#[repr(transparent)]`) to `u8`,
    // and `0u8` is `AtomicU8::new(0)`. Using `vec![0u8; len]` allocates via `calloc` so untouched pages never fault.
    unsafe { Box::from_raw(raw as *mut [AtomicU8]) }
}

impl SharedCache {
    fn new(cx: &Cx<'_>) -> SharedCache {
        let len = cx.tys.ents.len();
        let defs_len = cx.w.defs.len();
        SharedCache {
            ents_ptr: cx.tys.ents.as_ptr() as usize,
            ents_len: len,
            world_ptr: cx.w as *const World as usize,
            defs_len,
            ar_ptr: cx.ar.head.as_ptr() as usize,
            boxed: cx.tys.boxed,
            type_bits: zeroed_atomics(len),
            def_bits: zeroed_atomics(defs_len),
            sigs: std::array::from_fn(|_| Mutex::new(FxMap::default())),
            all_drop_adts: OnceLock::new(),
            unsafe_cell: OnceLock::new(),
            sym_promotable: OnceLock::new(),
        }
    }

    #[inline]
    fn matches(&self, cx: &Cx<'_>) -> bool {
        self.ents_ptr == cx.tys.ents.as_ptr() as usize
            && self.ents_len == cx.tys.ents.len()
            && self.world_ptr == cx.w as *const World as usize
            && self.defs_len == cx.w.defs.len()
            && self.ar_ptr == cx.ar.head.as_ptr() as usize
            && self.boxed == cx.tys.boxed
    }

    /// Ensures `slot` holds the shared cache for `cx` (zero locks and zero `Arc` refcount traffic after body #0).
    #[inline]
    pub(crate) fn ensure_slot(cx: &Cx<'_>, slot: &mut Option<Arc<SharedCache>>) {
        if slot.as_ref().is_some_and(|c| c.matches(cx)) {
            return;
        }
        Self::populate_slot(cx, slot);
    }

    #[cold]
    fn populate_slot(cx: &Cx<'_>, slot: &mut Option<Arc<SharedCache>>) {
        // Small synthetic unit tests keep an isolated cache; full builds (`std` has 500k+ types) share lock-free.
        let arc = if cx.tys.ents.len() < 4096 {
            Arc::new(SharedCache::new(cx))
        } else {
            let mut g = SHARED_CACHE.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = g.as_ref()
                && existing.matches(cx)
            {
                existing.clone()
            } else {
                let fresh = Arc::new(SharedCache::new(cx));
                *g = Some(fresh.clone());
                fresh
            }
        };
        *slot = Some(arc);
    }

    #[inline]
    pub fn carries_cached(&self, cx: &Cx<'_>, t: u32, memo: &mut FxMap<u32, bool>) -> bool {
        let i = t as usize;
        let b = self.type_bits[i].load(Ordering::Relaxed) & 0b0011;
        if b != 0 {
            return b == 2;
        }
        let c = cx.tys.carries(t, memo);
        self.type_bits[i].fetch_or(1 + c as u8, Ordering::Relaxed);
        c
    }

    #[inline]
    pub fn copy_cached(&self, cx: &Cx<'_>, t: u32, memo: &mut FxMap<u32, Copyness>) -> bool {
        let i = t as usize;
        let b = (self.type_bits[i].load(Ordering::Relaxed) >> 2) & 0b0011;
        if b != 0 {
            return b == 2;
        }
        if !memo.is_empty() {
            memo.clear();
        }
        let c = cx.tys.copy(t, &[], memo) == Copyness::Yes;
        self.type_bits[i].fetch_or((1 + c as u8) << 2, Ordering::Relaxed);
        c
    }

    #[inline]
    pub fn self_ref_cached(&self, cx: &Cx<'_>, d: u32) -> u8 {
        let i = d as usize;
        if i >= self.def_bits.len() {
            return crate::sig::self_ref_of(cx.ar, cx.w, d);
        }
        let b = self.def_bits[i].load(Ordering::Relaxed) & 0b0011;
        if b != 0 {
            return b - 1;
        }
        let sr = crate::sig::self_ref_of(cx.ar, cx.w, d).min(2);
        self.def_bits[i].fetch_or(sr + 1, Ordering::Relaxed);
        sr
    }

    #[inline]
    pub fn is_promotable_fn(&self, cx: &Cx<'_>, d: u32) -> bool {
        let i = d as usize;
        if i < self.def_bits.len() {
            let b = (self.def_bits[i].load(Ordering::Relaxed) >> 2) & 0b0011;
            if b != 0 {
                return b == 2;
            }
        }
        let p = self.sym_promotable(cx).is_some_and(|sym| {
            let node = cx.w.defs.get(i).map_or(u32::MAX, |x| x.node);
            node != u32::MAX && cx.ar.has_attr(node, sym)
        });
        if i < self.def_bits.len() {
            self.def_bits[i].fetch_or((1 + p as u8) << 2, Ordering::Relaxed);
        }
        p
    }

    #[inline]
    pub fn sig_cached(&self, cx: &Cx<'_>, d: u32, edition_2024: bool) -> Arc<crate::sig::Sig> {
        let stripe = &self.sigs[d as usize & 63];
        if let Some(s) = stripe.lock().unwrap_or_else(|e| e.into_inner()).get(&d) {
            return s.clone();
        }
        let parsed = Arc::new(crate::sig::read(cx.ar, cx.w, d, edition_2024));
        let mut g = stripe.lock().unwrap_or_else(|e| e.into_inner());
        g.entry(d).or_insert(parsed).clone()
    }

    #[inline]
    pub fn all_drop_adts(&self, cx: &Cx<'_>) -> &FxMap<u32, ()> {
        self.all_drop_adts.get_or_init(|| crate::tyq::all_drop_adts(cx.w, cx.tys.ents, cx.tys.boxed))
    }

    #[inline]
    pub fn unsafe_cell(&self, cx: &Cx<'_>) -> Option<u32> {
        *self.unsafe_cell.get_or_init(|| cx.f.def("core::cell::UnsafeCell"))
    }

    #[inline]
    pub fn sym_promotable(&self, cx: &Cx<'_>) -> Option<u32> {
        *self
            .sym_promotable
            .get_or_init(|| cx.f.syms.iter().position(|s| s == "rustc_promotable").map(|i| i as u32))
    }
}

/// An evaluated expression before it is consumed: a place, a value (its value id, or NONE when it carries no loans),
/// or nothing; with its type (0 when not known).
#[derive(Clone, Debug)]
pub enum OpK {
    P(Place),
    V(u32),
}

#[derive(Clone, Debug)]
pub struct Op {
    pub k: OpK,
    pub ty: u32,
    /// For a `Place` rooted at `Root::Temp`, the type of the temporary root (0 if none / local).
    pub root_ty: u32,
}

impl Op {
    pub fn none() -> Op {
        Op { k: OpK::V(NONE), ty: 0, root_ty: 0 }
    }
    pub fn val(v: u32, ty: u32) -> Op {
        Op { k: OpK::V(v), ty, root_ty: 0 }
    }
    pub fn place(p: Place, ty: u32) -> Op {
        Op { k: OpK::P(p), ty, root_ty: 0 }
    }
    pub fn place_root(p: Place, ty: u32, root_ty: u32) -> Op {
        Op { k: OpK::P(p), ty, root_ty }
    }
}

/// A loop or labeled block a `break` can leave.
pub(crate) struct Exit {
    pub label: u32,
    pub brk: u32,
    /// The `continue` target (NONE for a labeled block).
    pub cont: u32,
    /// The value `break v` flows into.
    pub val: u32,
    pub scope_depth: usize,
}

pub(crate) struct B<'a, 'c> {
    pub cx: &'c Cx<'a>,
    pub tb: &'c TypedBody,
    pub ir: &'c mut Ir,
    pub sigs: &'c mut crate::sig::Sigs,
    pub carry_memo: &'c mut FxMap<u32, bool>,
    pub copy_memo: &'c mut FxMap<u32, Copyness>,
    /// Shared lock-free per-build type/drop/sig cache (`type_bits`, `def_bits`, 64-stripe `sigs`, `all_drop_adts`).
    pub shared: &'c SharedCache,
    pub env: &'a [Clause],
    /// Whether this body is a function or method (temporary `E0515` applies; not `const`/`static` items).
    pub is_fn_body: bool,
    /// The current block (a block without predecessors once the code is unreachable).
    pub cur: u32,
    pub reachable: bool,
    /// Body node of a binding -> its local (NONE: none yet).
    pub local_of: Vec<u32>,
    /// Indices written into `local_of` for this body (sparse O(bindings) reset).
    pub local_dirty: Vec<u32>,
    /// Per body node: it has adjustments (a lookup in `TypedBody::adj` only then).
    pub has_adj: Vec<bool>,
    /// The scopes' locals, innermost last: `scope_locals[scope_marks[i]..]` are scope `i`'s and its inner ones'.
    pub scope_locals: Vec<u32>,
    pub scope_marks: Vec<usize>,
    /// Statement-scoped non-extended temporaries (`TempKind::Stmt`), killed at `;` (E0716).
    pub stmt_temps: Vec<u32>,
    pub stmt_marks: Vec<usize>,
    /// Initializer expression of the innermost enclosing `STMT_LET` (`NONE` when outside one), for temporary lifetime
    /// extension checks.
    pub let_init: u32,
    /// True while binding a `super let` (`k::F_SUPER`): bindings and extended temporaries live in the parent scope.
    pub super_let: bool,
    pub exits: Vec<Exit>,
    pub path_ix: FxMap<Place, u32>,
    /// Two-phase loans reserved and not yet activated, with the call node that activates them.
    pub pending: Vec<(u32, u32)>,
    pub errors: Vec<crate::Error>,
    pub closures: FxMap<u32, usize>,
    pub edition_2024: bool,
    /// The default binding mode while binding a pattern: 0 by value, 1 `ref`, 2 `ref mut`.
    pub dbm: u8,
}

/// Why the walk gave up.
pub type Gave = &'static str;

/// Sound O(N) pre-check: returns `true` only when `tb` mathematically cannot emit any borrowck error:
/// - No closures, async/gen, `format_args!`, uninitialized `let`, `&mut` types/borrows, overloaded `Deref`/`Index`,
///   `Fn`/`FnMut` calls, `Adj::Unsize`, `ref`/`ref mut` bindings, or `&mut self` methods;
/// - Every `E_ASSIGN`/`E_ASSIGN_OP` targets a direct `mut` by-value local (never combined with borrows or non-`Copy`
///   locals);
/// - Every shared borrow (`&expr`, `&self` autoref, overloaded `PartialEq`/`PartialOrd`) neither escapes nor coexists
///   with assignments or non-`Copy` locals;
/// - Every non-`Copy` local (including generic `T` / `Option<T>` / `Vec<T>`) is referenced at most once in a loop-free,
///   borrow-free, assign-free body with zero consumed non-`Copy` projections (`E_FIELD`/`E_INDEX`/`U_DEREF`/destructure).
///
/// Skips IR construction and dataflow completely on trivial `Copy`, `&self` getter/predicate, and single-use generic
/// constructor/wrapper bodies.
pub fn is_trivial_clean(cx: &Cx<'_>, tb: &TypedBody, sc: &mut crate::Scratch) -> bool {
    let b = &tb.body;
    let n = b.len();
    if n < 2 || !tb.closures.is_empty() {
        return false;
    }
    let mut has_autoref_shared = false;
    if !tb.adj.is_empty() {
        for (&node, adjs) in &tb.adj {
            for a in adjs {
                match a {
                    concorde_check::cx::Adj::Borrow { mutable: false } => {
                        let p = b.parent.get(node as usize).copied().unwrap_or(concorde_check::ast::NONE);
                        if p == concorde_check::ast::NONE || b.kind[p as usize] != k::E_METHOD {
                            return false;
                        }
                        has_autoref_shared = true;
                    }
                    concorde_check::cx::Adj::Borrow { mutable: true }
                    | concorde_check::cx::Adj::Deref { overloaded: true }
                    | concorde_check::cx::Adj::Unsize => return false,
                    _ => {}
                }
            }
        }
    }
    if !tb.callee.is_empty() {
        for &(d, _) in tb.callee.values() {
            if d == cx.fn_calls[0] || d == cx.fn_calls[1] {
                return false;
            }
        }
    }
    let bad_ty = |t: u32| -> bool { matches!(cx.tys.kind(t), tk::REF_MUT | tk::CLOSURE) };
    if bad_ty(tb.ret) {
        return false;
    }
    SharedCache::ensure_slot(cx, &mut sc.shared);
    let shared: &SharedCache = sc.shared.as_deref().unwrap();
    let (carry_memo, copy_memo) = (&mut sc.carry, &mut sc.copy);
    let copy_ok = |t: u32, copy_memo: &mut FxMap<u32, Copyness>| -> bool {
        if t == 0 || !cx.tys.ok(t) {
            return true;
        }
        let e = cx.tys.ents[t as usize];
        match e[0] {
            tk::BOOL
            | tk::CHAR
            | tk::INT
            | tk::UINT
            | tk::FLOAT
            | tk::NEVER
            | tk::PTR_CONST
            | tk::PTR_MUT
            | tk::REF
            | tk::FN_DEF
            | tk::FN_PTR => true,
            tk::ADT | tk::TUPLE | tk::ARRAY if e[3] & concorde_ty::consts::tf::HAS_PARAM == 0 => {
                shared.copy_cached(cx, t, copy_memo)
            }
            _ => false,
        }
    };
    let no_carry = |t: u32, carry_memo: &mut FxMap<u32, bool>| -> bool {
        if t == 0 || !cx.tys.ok(t) {
            return true;
        }
        let e = cx.tys.ents[t as usize];
        match e[0] {
            tk::REF | tk::REF_MUT => false,
            tk::BOOL
            | tk::CHAR
            | tk::INT
            | tk::UINT
            | tk::FLOAT
            | tk::NEVER
            | tk::PTR_CONST
            | tk::PTR_MUT
            | tk::STR
            | tk::FN_DEF
            | tk::FN_PTR
            | tk::DYN
            | tk::FOREIGN
            | tk::PARAM
            | tk::ALIAS_PROJ
            | tk::ALIAS_INHERENT
            | tk::ALIAS_FREE
            | tk::INFER
            | tk::ERROR => true,
            _ => !shared.carries_cached(cx, t, carry_memo),
        }
    };
    let is_scalar = |t: u32| -> bool {
        matches!(
            cx.tys.kind(t),
            tk::BOOL | tk::CHAR | tk::INT | tk::UINT | tk::FLOAT | tk::PTR_CONST | tk::PTR_MUT | tk::NEVER
        )
    };
    let alias_root = |mut d: u32| -> u32 {
        for _ in 0..64 {
            match b.alias.get(d as usize) {
                Some(&a) if a != concorde_check::ast::NONE => d = a,
                _ => break,
            }
        }
        d
    };
    let is_mut_local_lhs = |lhs: u32| -> bool {
        if b.kind[lhs as usize] != k::E_PATH {
            return false;
        }
        let r = b.res[lhs as usize];
        if concorde_resolve::consts::res::class(r) != concorde_resolve::consts::res::LOCAL {
            return false;
        }
        let d = alias_root(concorde_resolve::consts::res::payload(r));
        let Some(&kd) = b.kind.get(d as usize) else { return false };
        let fl = b.flags[d as usize];
        (matches!(kd, k::PAT_IDENT | k::PAT_FIELD) && fl & k::F_PAT_MUT != 0 && fl & k::F_PAT_REF == 0)
            || (kd == k::SELF_PARAM && fl & (k::F_SELF_MUT | k::F_REF) == k::F_SELF_MUT)
    };
    let is_place_base = |mut cur: u32| -> bool {
        for _ in 0..4 {
            let p = b.parent[cur as usize];
            if p == concorde_check::ast::NONE {
                return false;
            }
            match b.kind[p as usize] {
                k::E_PAREN if tb.adj.is_empty() || !tb.adj.contains_key(&cur) => cur = p,
                k::E_FIELD | k::E_TUPLE_FIELD | k::E_INDEX | k::E_MATCH => {
                    return b.children(p).find(|&c| b.kind[c as usize] != k::ATTR) == Some(cur);
                }
                k::E_LET => {
                    return b.children(p).filter(|&c| b.kind[c as usize] != k::ATTR).nth(1) == Some(cur);
                }
                k::E_UNARY if b.flags[p as usize] & 3 == k::U_DEREF => return true,
                _ => return false,
            }
        }
        false
    };
    let mut has_shared_ref = false;
    let mut has_assign = false;
    let mut has_loop = false;
    let mut has_non_copy_local = false;
    let mut non_copy_locals = [0u32; 8];
    let mut n_non_copy_locals = 0usize;
    let mut has_carry_escape = !no_carry(tb.ret, carry_memo);
    for i in 0..n {
        let kd = b.kind[i];
        let fl = b.flags[i];
        let t = tb.ty.get(i).copied().unwrap_or(0);
        if t != 0 && bad_ty(t) {
            return false;
        }
        let pt = tb.pexp.get(i).copied().unwrap_or(0);
        if pt != 0 && pt != t && bad_ty(pt) {
            return false;
        }
        match kd {
            k::E_FORMAT_ARGS | k::E_CLOSURE => return false,
            k::E_PATH | k::E_FIELD_INIT if kd == k::E_PATH || b.size[i] == 1 => {
                let r = b.res[i];
                if concorde_resolve::consts::res::class(r) == concorde_resolve::consts::res::LOCAL {
                    let d = alias_root(concorde_resolve::consts::res::payload(r));
                    let mut lt = tb.ty.get(d as usize).copied().unwrap_or(0);
                    if lt == 0 {
                        lt = tb.pexp.get(d as usize).copied().unwrap_or(0);
                    }
                    if (lt != 0 && !copy_ok(lt, copy_memo)) || (t != 0 && t != lt && !copy_ok(t, copy_memo)) {
                        has_non_copy_local = true;
                        if non_copy_locals[..n_non_copy_locals].contains(&d)
                            || n_non_copy_locals >= non_copy_locals.len()
                        {
                            return false;
                        }
                        non_copy_locals[n_non_copy_locals] = d;
                        n_non_copy_locals += 1;
                    }
                }
            }
            k::E_FIELD | k::E_TUPLE_FIELD => {
                if t != 0 && !copy_ok(t, copy_memo) && !is_place_base(i as u32) {
                    return false;
                }
            }
            k::E_STRUCT => {
                if fl & k::F_HAS_BASE != 0 && t != 0 && !copy_ok(t, copy_memo) {
                    return false;
                }
            }
            k::E_BINARY => {
                let opk = fl & k::F_OP_MASK;
                if (k::B_EQ..=k::B_GE).contains(&opk) {
                    let mut ch = b.children(i as u32).filter(|&c| b.kind[c as usize] != k::ATTR);
                    let (Some(lhs), Some(rhs)) = (ch.next(), ch.next()) else { return false };
                    let lt = tb.ty.get(lhs as usize).copied().unwrap_or(0);
                    let rt = tb.ty.get(rhs as usize).copied().unwrap_or(0);
                    if tb.callee.contains_key(&(i as u32)) || !is_scalar(lt) || !is_scalar(rt) {
                        has_autoref_shared = true;
                    }
                }
            }
            k::E_ASSIGN => {
                let Some(lhs) = b.children(i as u32).find(|&c| b.kind[c as usize] != k::ATTR) else {
                    return false;
                };
                if !is_mut_local_lhs(lhs) {
                    return false;
                }
                has_assign = true;
            }
            k::E_ASSIGN_OP => {
                if tb.callee.contains_key(&(i as u32)) {
                    return false;
                }
                let mut ch = b.children(i as u32).filter(|&c| b.kind[c as usize] != k::ATTR);
                let (Some(lhs), Some(rhs)) = (ch.next(), ch.next()) else { return false };
                let (lt, rt) = (tb.ty.get(lhs as usize).copied().unwrap_or(0), tb.ty.get(rhs as usize).copied().unwrap_or(0));
                if !is_scalar(lt) || !is_scalar(rt) || !is_mut_local_lhs(lhs) {
                    return false;
                }
                has_assign = true;
            }
            k::E_REF => {
                if fl & k::F_REF_MUT != 0 {
                    return false;
                }
                if fl & k::F_REF_RAW == 0 {
                    has_shared_ref = true;
                }
            }
            k::E_INDEX => {
                if tb.callee.contains_key(&(i as u32)) {
                    return false;
                }
                let Some(c) = b.children(i as u32).find(|&c| b.kind[c as usize] != k::ATTR) else {
                    return false;
                };
                let mut ct = tb.ty.get(c as usize).copied().unwrap_or(0);
                if cx.tys.kind(ct) == tk::REF {
                    ct = cx.tys.pointee(ct).unwrap_or(0);
                }
                if !matches!(cx.tys.kind(ct), tk::ARRAY | tk::SLICE) {
                    return false;
                }
                if t != 0 && !copy_ok(t, copy_memo) && !is_place_base(i as u32) {
                    return false;
                }
            }
            k::E_METHOD => {
                // Allow a method call only when it cannot take `&mut self` and its return type carries no loans
                // (so any shared autoref borrow dies immediately at the call and cannot conflict or escape).
                if t == 0 || !no_carry(t, carry_memo) {
                    return false;
                }
                let Some(&(d, ref args)) = tb.callee.get(&(i as u32)) else { return false };
                let sr = shared.self_ref_cached(cx, d);
                if sr == 2 {
                    return false;
                }
                if sr == 0 && args.first().is_some_and(|&a| cx.tys.kind(a) == tk::REF_MUT) {
                    return false;
                }
                if sr == 1 || args.first().is_some_and(|&a| cx.tys.kind(a) == tk::REF) {
                    has_autoref_shared = true;
                } else if let Some(c) = b.children(i as u32).find(|&c| b.kind[c as usize] != k::ATTR) {
                    let rt = tb.ty.get(c as usize).copied().unwrap_or(0);
                    if matches!(cx.tys.kind(rt), tk::STR | tk::SLICE | tk::DYN) {
                        has_autoref_shared = true;
                    }
                }
            }
            k::E_UNARY if fl & 3 == k::U_DEREF => {
                // Allow only builtin deref of `&T` / `*const T` / `*mut T` (never overloaded `Deref`, `&mut`, or `Box`).
                let Some(c) = b.children(i as u32).find(|&c| b.kind[c as usize] != k::ATTR) else {
                    return false;
                };
                let ct = tb.ty.get(c as usize).copied().unwrap_or(0);
                if !matches!(cx.tys.kind(ct), tk::REF | tk::PTR_CONST | tk::PTR_MUT) {
                    return false;
                }
                if t != 0 && !copy_ok(t, copy_memo) && !is_place_base(i as u32) {
                    return false;
                }
            }
            k::E_BLOCK => {
                if fl & (k::F_ASYNC | k::F_GEN) != 0 {
                    return false;
                }
                if t != 0 && !no_carry(t, carry_memo) {
                    has_carry_escape = true;
                }
            }
            k::E_IF | k::E_MATCH => {
                if t != 0 && !no_carry(t, carry_memo) {
                    has_carry_escape = true;
                }
            }
            k::E_LOOP | k::E_WHILE | k::E_FOR => {
                has_loop = true;
                if t != 0 && !no_carry(t, carry_memo) {
                    has_carry_escape = true;
                }
            }
            k::STMT_LET if fl & k::F_LET_INIT == 0 => return false,
            k::PAT_IDENT | k::PAT_FIELD => {
                let is_bind = (kd == k::PAT_IDENT || b.size[i] == 1)
                    && b.res.get(i).is_some_and(|&r| r == 0 || concorde_resolve::consts::res::class(r) == concorde_resolve::consts::res::LOCAL);
                if !is_bind {
                    continue;
                }
                if fl & k::F_PAT_REF != 0 || matches!(tb.bm.get(i).copied(), Some(1 | 2)) {
                    return false;
                }
                let p = b.parent[i];
                if p != concorde_check::ast::NONE && b.kind[p as usize] != k::PARAM {
                    if (t != 0 && !no_carry(t, carry_memo)) || (pt != 0 && !no_carry(pt, carry_memo)) {
                        has_carry_escape = true;
                    }
                }
                if (t != 0 && !copy_ok(t, copy_memo)) || (pt != 0 && pt != t && !copy_ok(pt, copy_memo)) {
                    has_non_copy_local = true;
                    if fl & k::F_HAS_SUB != 0
                        || p == concorde_check::ast::NONE
                        || !matches!(b.kind[p as usize], k::PARAM | k::STMT_LET)
                    {
                        return false;
                    }
                }
            }
            k::SELF_PARAM => {
                if t != 0 && !copy_ok(t, copy_memo) {
                    has_non_copy_local = true;
                }
            }
            _ => {}
        }
        if (has_shared_ref && has_carry_escape)
            || ((has_shared_ref || has_autoref_shared) && (has_assign || has_non_copy_local))
            || (has_non_copy_local && (has_loop || has_assign))
        {
            return false;
        }
    }
    true
}

pub fn build(cx: &Cx<'_>, tb: &TypedBody, sc: &mut crate::Scratch) -> Result<Vec<crate::Error>, Gave> {
    sc.ir.clear();
    SharedCache::ensure_slot(cx, &mut sc.shared);
    let shared: &SharedCache = sc.shared.as_deref().unwrap();
    let env: &[Clause] = match cx.w.env_of.get(&tb.def) {
        Some(&i) => cx.w.envs.get(i as usize).map_or(&[], |v| v.as_slice()),
        None => &[],
    };
    let krate = cx.f.krate.get(tb.def as usize).copied().unwrap_or(0);
    let edition_2024 = cx.f.crate_edition.get(krate as usize).is_some_and(|&e| e >= 2024);
    let is_fn_body = matches!(cx.w.kind(tb.def), dk::FN | dk::ASSOC_FN);
    // (The `carries` memo holds across bodies: it does not depend on the param env.)
    if !sc.copy.is_empty() {
        sc.copy.clear();
    }
    let mut keep = std::mem::take(&mut sc.keep);
    let body_len = tb.body.len();
    if keep.local_of.len() < body_len {
        keep.local_of.resize(body_len, NONE);
    }
    keep.local_dirty.clear();
    keep.scope_locals.clear();
    keep.scope_marks.clear();
    keep.stmt_temps.clear();
    keep.stmt_marks.clear();
    keep.exits.clear();
    keep.pending.clear();
    if !tb.adj.is_empty() {
        if keep.has_adj.len() < body_len {
            keep.has_adj.resize(body_len, false);
        }
        for &n in tb.adj.keys() {
            if let Some(x) = keep.has_adj.get_mut(n as usize) {
                *x = true;
            }
        }
    }
    if !keep.path_ix.is_empty() {
        keep.path_ix.clear();
    }
    if !keep.closures.is_empty() {
        keep.closures.clear();
    }
    if !tb.closures.is_empty() {
        keep.closures.extend(tb.closures.iter().enumerate().map(|(i, c)| (c.node, i)));
    }
    let mut b = B {
        cx,
        tb,
        ir: &mut sc.ir,
        sigs: &mut sc.sigs,
        carry_memo: &mut sc.carry,
        copy_memo: &mut sc.copy,
        shared,
        env,
        is_fn_body,
        cur: 0,
        reachable: true,
        local_of: std::mem::take(&mut keep.local_of),
        local_dirty: std::mem::take(&mut keep.local_dirty),
        has_adj: std::mem::take(&mut keep.has_adj),
        scope_locals: std::mem::take(&mut keep.scope_locals),
        scope_marks: std::mem::take(&mut keep.scope_marks),
        stmt_temps: std::mem::take(&mut keep.stmt_temps),
        stmt_marks: std::mem::take(&mut keep.stmt_marks),
        let_init: NONE,
        super_let: false,
        exits: std::mem::take(&mut keep.exits),
        path_ix: std::mem::take(&mut keep.path_ix),
        pending: std::mem::take(&mut keep.pending),
        errors: vec![],
        closures: std::mem::take(&mut keep.closures),
        edition_2024,
        dbm: 0,
    };
    let r = b.body();
    let errors = std::mem::take(&mut b.errors);
    for &n in &b.local_dirty {
        b.local_of[n as usize] = NONE;
    }
    b.local_dirty.clear();
    if !tb.adj.is_empty() {
        for &n in tb.adj.keys() {
            if let Some(x) = b.has_adj.get_mut(n as usize) {
                *x = false;
            }
        }
    }
    keep.local_of = std::mem::take(&mut b.local_of);
    keep.local_dirty = std::mem::take(&mut b.local_dirty);
    keep.has_adj = std::mem::take(&mut b.has_adj);
    keep.scope_locals = std::mem::take(&mut b.scope_locals);
    keep.scope_marks = std::mem::take(&mut b.scope_marks);
    keep.stmt_temps = std::mem::take(&mut b.stmt_temps);
    keep.stmt_marks = std::mem::take(&mut b.stmt_marks);
    keep.exits = std::mem::take(&mut b.exits);
    keep.path_ix = std::mem::take(&mut b.path_ix);
    keep.pending = std::mem::take(&mut b.pending);
    keep.closures = std::mem::take(&mut b.closures);
    sc.keep = keep;
    r.map(|_| errors)
}

/// The walk's maps, kept from body to body (cleared, their memory reused).
#[derive(Default)]
pub struct Keep {
    pub scope_locals: Vec<u32>,
    pub scope_marks: Vec<usize>,
    pub stmt_temps: Vec<u32>,
    pub stmt_marks: Vec<usize>,
    pub(crate) exits: Vec<Exit>,
    pub pending: Vec<(u32, u32)>,
    pub local_of: Vec<u32>,
    pub local_dirty: Vec<u32>,
    pub has_adj: Vec<bool>,
    pub path_ix: FxMap<Place, u32>,
    pub closures: FxMap<u32, usize>,
}

impl B<'_, '_> {
    // ---- blocks and points

    pub fn new_block(&mut self) -> u32 {
        let pts = self.ir.spare_pts.pop().unwrap_or_default();
        let succ = self.ir.spare_succ.pop().unwrap_or_default();
        self.ir.blocks.push(pts);
        self.ir.succ.push(succ);
        (self.ir.blocks.len() - 1) as u32
    }

    pub fn pt(&mut self, op: u8, a: u32, b: u32, node: u32) {
        match op {
            op::MOVE | op::DECL => self.ir.n_moves += 1,
            op::ASSIGN if !self.ir.locals[a as usize].mutable => self.ir.n_assigns += 1,
            _ => {}
        }
        let c = self.cur as usize;
        self.ir.blocks[c].push(Pt { op, a, b, node });
    }

    /// An edge from the current block to `to` (none from unreachable code).
    pub fn goto(&mut self, to: u32) {
        if self.reachable {
            let c = self.cur as usize;
            if !self.ir.succ[c].contains(&to) {
                self.ir.succ[c].push(to);
            }
        }
    }

    /// Continues in `b` (reachable).
    pub fn enter(&mut self, b: u32) {
        self.cur = b;
        self.reachable = true;
    }

    /// The code from here on is unreachable: its points go to a block nothing jumps to.
    pub fn unreachable(&mut self) {
        let b = self.new_block();
        self.cur = b;
        self.reachable = false;
    }

    /// Jumps to `to` and goes on in a fresh block reachable from `to`'s other predecessors only.
    pub fn jump(&mut self, to: u32) {
        self.goto(to);
        self.unreachable();
    }

    // ---- values

    pub fn new_val(&mut self) -> u32 {
        self.ir.n_vals += 1;
        self.ir.n_vals - 1
    }

    /// A value for a result of type `t`, if `t` can carry loans.
    pub fn val_for(&mut self, t: u32) -> u32 {
        if self.carries(t) { self.new_val() } else { NONE }
    }

    #[inline]
    pub fn carries(&mut self, t: u32) -> bool {
        if !self.cx.tys.ok(t) {
            return false;
        }
        match self.cx.tys.ents[t as usize][0] {
            tk::REF | tk::REF_MUT => return true,
            tk::BOOL
            | tk::CHAR
            | tk::INT
            | tk::UINT
            | tk::FLOAT
            | tk::NEVER
            | tk::PTR_CONST
            | tk::PTR_MUT
            | tk::STR
            | tk::FN_DEF
            | tk::FN_PTR
            | tk::DYN
            | tk::FOREIGN
            | tk::PARAM
            | tk::ALIAS_PROJ
            | tk::ALIAS_INHERENT
            | tk::ALIAS_FREE
            | tk::INFER
            | tk::ERROR => return false,
            _ => {}
        }
        self.shared.carries_cached(self.cx, t, self.carry_memo)
    }

    #[inline]
    pub fn is_copy(&mut self, t: u32) -> bool {
        if !self.cx.tys.ok(t) {
            return true;
        }
        let e = self.cx.tys.ents[t as usize];
        match e[0] {
            tk::BOOL
            | tk::CHAR
            | tk::INT
            | tk::UINT
            | tk::FLOAT
            | tk::NEVER
            | tk::PTR_CONST
            | tk::PTR_MUT
            | tk::REF
            | tk::FN_DEF
            | tk::FN_PTR => return true,
            tk::REF_MUT | tk::STR | tk::SLICE | tk::DYN | tk::FOREIGN => return false,
            _ => {}
        }
        // A type without parameters is `Copy` or not whatever the param env.
        if e[3] & concorde_ty::consts::tf::HAS_PARAM == 0 {
            return self.shared.copy_cached(self.cx, t, self.copy_memo);
        }
        self.cx.tys.copy(t, self.env, self.copy_memo) == Copyness::Yes
    }

    /// Loans in slot `from` flow into slot `to`.
    pub fn edge(&mut self, from: u32, to: u32) {
        if from != to {
            self.ir.edges.push((from, to));
        }
    }

    /// Every loan value `src` holds (bucket `sb`: TOP, INNER or ALL) flows into value `dst`'s bucket `db`.
    pub fn flow(&mut self, src: u32, sb: u8, dst: u32, db: u8) {
        if src == NONE || dst == NONE {
            return;
        }
        let dbs: &[u8] = if db == ALL { &[TOP, INNER] } else { std::slice::from_ref(&db) };
        let sbs: &[u8] = if sb == ALL { &[TOP, INNER] } else { std::slice::from_ref(&sb) };
        for &s in sbs {
            for &d in dbs {
                self.edge(Ir::slot(src, s), Ir::slot(dst, d));
            }
        }
    }

    /// `src`'s loans into `dst`, bucket for bucket.
    pub fn flow_same(&mut self, src: u32, dst: u32) {
        self.flow(src, TOP, dst, TOP);
        self.flow(src, INNER, dst, INNER);
    }

    pub fn use_val(&mut self, v: u32, node: u32) {
        if v != NONE {
            self.pt(op::USE, v, 0, node);
        }
    }

    pub fn def_val(&mut self, v: u32, node: u32) {
        if v != NONE {
            self.pt(op::DEF, v, 0, node);
        }
    }

    // ---- locals, places, paths

    /// The local of binding node `node` (declared on first sight).
    pub fn local(&mut self, node: u32) -> u32 {
        let node = self.alias_root(node);
        if let Some(&l) = self.local_of.get(node as usize)
            && l != NONE
        {
            return l;
        }
        let ty = self.tb.ty.get(node as usize).copied().unwrap_or(0);
        // `mut x` (not `ref mut x`, whose `mut` is the reference's).
        let mutable = self.tb.body.kind.get(node as usize).is_some_and(|&kd| {
            let fl = self.tb.body.flags[node as usize];
            matches!(kd, k::PAT_IDENT | k::PAT_FIELD) && fl & k::F_PAT_MUT != 0 && fl & k::F_PAT_REF == 0
        }) || self.tb.body.kind.get(node as usize) == Some(&k::SELF_PARAM)
            && self.tb.body.flags[node as usize] & (k::F_SELF_MUT | k::F_REF) == k::F_SELF_MUT;
        self.add_local(node, ty, mutable, false)
    }

    pub fn add_local(&mut self, node: u32, ty: u32, mutable: bool, param: bool) -> u32 {
        let val = self.val_for(ty);
        let l = self.ir.locals.len() as u32;
        let path = self.ir.paths.len() as u32;
        self.ir.paths.push(Place::local(l));
        self.ir.locals.push(Local { node, mutable, val, path, ty, param, moved: false, temp: TempKind::None });
        if (node as usize) < self.local_of.len() {
            if self.local_of[node as usize] == NONE {
                self.local_dirty.push(node);
            }
            self.local_of[node as usize] = l;
        }
        l
    }

    /// Temporary local for a non-promoted rvalue borrow (no value/move-path overhead).
    pub fn add_temp_local(&mut self, ty: u32, temp: TempKind) -> u32 {
        let l = self.ir.locals.len() as u32;
        self.ir.locals.push(Local { node: NONE, mutable: true, val: NONE, path: NONE, ty, param: false, moved: false, temp });
        l
    }

    #[inline]
    pub fn alias_root(&self, node: u32) -> u32 {
        let al = &self.tb.body.alias;
        let Some(&a) = al.get(node as usize) else { return node };
        if a == concorde_check::ast::NONE {
            return node;
        }
        let mut d = a;
        for _ in 0..63 {
            match al.get(d as usize) {
                Some(&next) if next != concorde_check::ast::NONE => d = next,
                _ => break,
            }
        }
        d
    }

    pub fn place_id(&mut self, p: &Place) -> u32 {
        let i = self.ir.places.len() as u32;
        self.ir.places.push(p.clone());
        i
    }

    /// The move path of `p` when it is one (a local through fields, box derefs, and constant-index array elements).
    pub fn path_of(&mut self, p: &Place) -> Option<u32> {
        if !matches!(p.root, Root::Local(_)) {
            return None;
        }
        if !p.projs.iter().all(|x| x.in_move_path()) {
            return None;
        }
        if p.projs.is_empty()
            && let Root::Local(l) = p.root
        {
            return Some(self.ir.locals[l as usize].path);
        }
        if let Some(&i) = self.path_ix.get(p) {
            return Some(i);
        }
        let i = self.ir.paths.len() as u32;
        self.ir.paths.push(*p);
        self.path_ix.insert(*p, i);
        Some(i)
    }

    /// The value of the root of `p` (NONE for none).
    pub fn root_val(&self, p: &Place) -> u32 {
        match p.root {
            Root::Local(l) => self.ir.locals[l as usize].val,
            Root::Temp(v) => v,
            Root::Other => NONE,
        }
    }

    /// The slots the value at place `p` holds its loans in: `(top sources, inner sources)`.
    pub(crate) fn place_slots(&self, p: &Place) -> Slots {
        let v = self.root_val(p);
        if v == NONE {
            return Slots { top: [0; 2], n_top: 0, inner: [0; 2], n_inner: 0 };
        }
        let (t, i) = (Ir::slot(v, TOP), Ir::slot(v, INNER));
        match p.projs.iter().position(|x| matches!(x, Proj::Deref(Ptr::Shared | Ptr::Mut | Ptr::Raw { .. }))) {
            None => Slots { top: [t, 0], n_top: 1, inner: [i, 0], n_inner: 1 },
            Some(0) => Slots { top: [i, 0], n_top: 1, inner: [i, 0], n_inner: 1 },
            Some(_) => Slots { top: [t, i], n_top: 2, inner: [t, i], n_inner: 2 },
        }
    }

    /// A use of the root's value when reading `p` reads it (a local's value read whole or in part).
    pub fn use_root(&mut self, p: &Place, node: u32) {
        let v = self.root_val(p);
        self.use_val(v, node);
    }

    // ---- consuming and borrowing

    /// The value of `o`: a place is copied or moved out (by its type), a value is itself.
    pub fn consume(&mut self, o: Op, node: u32) -> u32 {
        match o.k {
            OpK::V(v) => v,
            OpK::P(p) => self.read_place(&p, o.ty, o.root_ty, node, true),
        }
    }

    /// Reads place `p` of type `ty` into a new value (moving it out when `ty` is not `Copy` and `may_move`).
    pub fn read_place(&mut self, p: &Place, ty: u32, root_ty: u32, node: u32, may_move: bool) -> u32 {
        let moves = may_move && ty != 0 && !self.is_copy(ty);
        let v = self.val_for(ty);
        self.def_val(v, node);
        if let Root::Local(_) = p.root {
            let id = self.place_id(p);
            self.pt(op::ACCESS, id, if moves { acc::MOVE } else { acc::READ }, node);
            if moves && let Some(path) = self.path_of(p) {
                self.pt(op::MOVE, path, 0, node);
                if let Root::Local(l) = p.root {
                    self.ir.locals[l as usize].moved = true;
                }
            }
        }
        if moves && !p.projs.is_empty() {
            self.check_illegal_move(p, root_ty, node);
        }
        self.use_root(p, node);
        if v != NONE {
            let slots = self.place_slots(p);
            for &s in slots.tops() {
                self.edge(s, Ir::slot(v, TOP));
            }
            for &s in slots.inners() {
                self.edge(s, Ir::slot(v, INNER));
            }
        }
        v
    }

    /// E0507 / E0508 / E0509: illegal non-`Copy` move out of a reference, array/slice by index, or `Drop` type.
    fn check_illegal_move(&mut self, p: &Place, root_ty: u32, node: u32) {
        let last_ptr = p.projs.iter().rev().find_map(|x| match x {
            Proj::Deref(Ptr::Raw { .. }) => Some(Ptr::Raw { mutable: false }),
            Proj::Deref(Ptr::Shared) => Some(Ptr::Shared),
            Proj::Deref(Ptr::Mut) => Some(Ptr::Mut),
            _ => None,
        });
        if matches!(last_ptr, Some(Ptr::Raw { .. })) {
            return;
        }
        let subject = match p.root {
            Root::Local(l) => self.ir.locals[l as usize].node,
            _ => NONE,
        };
        if matches!(last_ptr, Some(Ptr::Shared | Ptr::Mut)) {
            let elem = p.projs.iter().rev().find(|x| !matches!(x, Proj::Field(_)));
            let (code, msg) = if matches!(elem, Some(Proj::Index | Proj::Elem { .. } | Proj::Sub { .. })) {
                (508, "cannot move out of type, a non-copy array")
            } else {
                (507, "cannot move out of a value which is behind a reference")
            };
            self.errors.push(crate::Error { code, node, msg: msg.into(), subject });
            return;
        }
        // Moving out of an owned array/slice (or `Box<[T]>`) via runtime index `arr[i]`: E0508.
        if p.projs.iter().any(|x| matches!(x, Proj::Index)) {
            self.errors.push(crate::Error {
                code: 508,
                node,
                msg: "cannot move out of type, a non-copy array".into(),
                subject,
            });
            return;
        }
        // Moving a projected field/element out of an ADT implementing `Drop` (excluding `Box<T>`): E0509.
        self.check_move_out_of_drop(p, root_ty, node, subject);
    }

    fn check_move_out_of_drop(&mut self, p: &Place, root_ty: u32, node: u32, subject: u32) {
        let mut t = match p.root {
            Root::Local(l) => self.ir.locals[l as usize].ty,
            Root::Temp(_) => root_ty,
            Root::Other => return,
        };
        let mut last_adt_args: u32 = 0;
        for &proj in p.projs.iter() {
            if !self.cx.tys.ok(t) {
                return;
            }
            let mut e = self.cx.tys.ent(t);
            if e[0] == tk::PARAM && last_adt_args != 0 {
                let args = self.cx.tys.list(last_adt_args);
                if let Some(&sub) = args.get(e[1] as usize)
                    && sub & concorde_ty::consts::CONST_TAG == 0
                    && self.cx.tys.ok(sub)
                {
                    t = sub;
                    e = self.cx.tys.ent(t);
                } else {
                    return;
                }
            }
            if e[0] == tk::ADT && self.shared.all_drop_adts(self.cx).contains_key(&e[1]) {
                self.errors.push(crate::Error {
                    code: 509,
                    node,
                    msg: "cannot move out of type which implements the `Drop` trait".into(),
                    subject,
                });
                return;
            }
            match proj {
                Proj::Deref(Ptr::Box) => {
                    t = self.cx.tys.pointee(t).unwrap_or(0);
                    last_adt_args = 0;
                }
                Proj::Deref(_) => return,
                Proj::Field(idx) => match e[0] {
                    tk::TUPLE => {
                        t = self.cx.tys.list(e[1]).get(idx as usize).copied().unwrap_or(0);
                        last_adt_args = 0;
                    }
                    tk::ADT if self.cx.w.kind(e[1]) == dk::STRUCT && idx < 0x3FFF_FFFF => {
                        last_adt_args = e[2];
                        t = self
                            .cx
                            .f
                            .fields
                            .get(&e[1])
                            .and_then(|fs| fs.get(idx as usize))
                            .and_then(|&fd| self.cx.w.ty_of.get(fd as usize).copied())
                            .unwrap_or(0);
                    }
                    _ => return,
                },
                Proj::Elem { .. } => {
                    t = if matches!(e[0], tk::ARRAY | tk::SLICE) { e[1] } else { 0 };
                    last_adt_args = 0;
                }
                Proj::Index | Proj::Sub { .. } => return,
            }
        }
    }

    /// Borrows `o` (shared or mutable; `two_phase` reserves until the call `call` activates it). Returns the
    /// reference's value.
    pub fn borrow(&mut self, o: Op, mutable: bool, two_phase: Option<u32>, node: u32, check_mut: bool) -> u32 {
        self.borrow_expr(None, o, mutable, two_phase, node, check_mut)
    }

    /// Borrows `o` coming from AST expression `expr_node`: like `borrow`, and for non-promoted temporaries in a
    /// function body, creates a block-extended (`E0515`) or statement-scoped (`E0716`/`E0515`) temporary local.
    pub fn borrow_expr(
        &mut self,
        expr_node: Option<u32>,
        o: Op,
        mutable: bool,
        two_phase: Option<u32>,
        node: u32,
        check_mut: bool,
    ) -> u32 {
        let t = self.new_val();
        // The reference is made before the loan comes into scope, so the loan's region starts with it.
        self.def_val(t, node);
        match o.k {
            OpK::V(v) => {
                // A borrow of a temporary: the reference holds what the value holds.
                self.flow(v, ALL, t, INNER);
                if self.is_fn_body && let Some(c) = expr_node {
                    self.maybe_temp_loan(c, o.ty, mutable, two_phase, node, t);
                }
            }
            OpK::P(p) => {
                // A borrow of data behind a shared reference or a raw pointer takes no loan (rustc's
                // `ignore_borrow`: the reference is `Copy`, the data frozen or untracked); its access is still checked.
                let untracked = p.projs.iter().any(|x| matches!(x, Proj::Deref(Ptr::Shared | Ptr::Raw { .. })));
                if let Root::Local(_) = p.root
                    && untracked
                {
                    if mutable && check_mut {
                        self.check_mutable(&p, node, true);
                    }
                    let id = self.place_id(&p);
                    self.pt(op::ACCESS, id, if mutable { acc::BORROW_MUT } else { acc::BORROW }, node);
                } else if let Root::Local(_) = p.root {
                    if mutable && check_mut {
                        self.check_mutable(&p, node, true);
                    }
                    let id = self.place_id(&p);
                    let kind = match (mutable, two_phase) {
                        (true, Some(_)) => acc::RESERVE,
                        (true, None) => acc::BORROW_MUT,
                        (false, _) => acc::BORROW,
                    };
                    self.pt(op::ACCESS, id, kind, node);
                    let loan = self.ir.loans.len() as u32;
                    self.ir.loans.push(Loan {
                        place: id,
                        mutable,
                        two_phase: two_phase.is_some(),
                        node,
                        slot: Ir::slot(t, TOP),
                    });
                    self.pt(op::LOAN, loan, 0, node);
                    if let Some(call) = two_phase {
                        self.pending.push((loan, call));
                    }
                } else if self.is_fn_body
                    && matches!(p.root, Root::Temp(_))
                    && !p.through_ptr()
                    && let Some(c) = expr_node
                {
                    self.maybe_temp_loan(c, o.ty, mutable, two_phase, node, t);
                }
                // A borrow uses the local (its regions must be live where the reference is made).
                self.use_root(&p, node);
                self.reborrow_flows(&p, t, mutable);
            }
        }
        t
    }

    fn maybe_temp_loan(&mut self, c: u32, ty: u32, mutable: bool, two_phase: Option<u32>, node: u32, t: u32) {
        let in_stmt = !self.stmt_marks.is_empty();
        let extended = in_stmt && self.is_extended_in_let(node);
        if in_stmt && !extended {
            if !self.is_dead_method_recv(node) && !self.is_promotable(c, mutable, ty) {
                self.add_temp_loan(ty, TempKind::Stmt, mutable, two_phase, node, t);
            }
        } else if self.ir.ret_val != NONE && !self.is_promotable(c, mutable, ty) {
            self.add_temp_loan(ty, TempKind::Block, mutable, two_phase, node, t);
        }
    }

    /// True if `node` is the receiver of a method call whose return type carries no loans and whose extra arguments
    /// cannot receive a loan via `&mut` invariance (so a borrow of the receiver cannot outlive the call expression).
    fn is_dead_method_recv(&mut self, node: u32) -> bool {
        let p = self.tb.body.parent[node as usize];
        if p == concorde_check::ast::NONE || self.kind(p) != k::E_METHOD {
            return false;
        }
        let kids = self.kids(p);
        kids.first() == Some(&node)
            && !self.carries(self.nty(p))
            && kids.get(2..).is_none_or(|args| args.iter().all(|&a| self.cx.tys.kind(self.nty(a)) != tk::REF_MUT))
    }

    /// Whether borrow `borrow_node` (`&expr`, `&mut expr`, or an overloaded `Deref`/`Index` projection under one) is
    /// in a temporary-lifetime-extending position of the innermost enclosing `let pat = init;` initializer.
    fn is_extended_in_let(&self, borrow_node: u32) -> bool {
        if self.let_init == NONE {
            return false;
        }
        let mut cur = borrow_node;
        // Phase 1: when borrowing inside a place projection (`&*make_deref()`, `&make_vec()[i]`, `&make_deref().f`),
        // walk up through extending place projections until the enclosing non-raw `&` / `&mut` (`E_REF`).
        if self.kind(cur) != k::E_REF {
            let mut found_ref = false;
            for _ in 0..64 {
                let p = self.tb.body.parent[cur as usize];
                if p == concorde_check::ast::NONE {
                    return false;
                }
                match self.kind(p) {
                    k::E_PAREN => {}
                    k::E_UNARY if self.fl(p) & 3 == k::U_DEREF => {}
                    k::E_FIELD | k::E_TUPLE_FIELD | k::E_INDEX => {
                        if self.kids(p).first() != Some(&cur) {
                            return false;
                        }
                    }
                    k::E_REF if self.fl(p) & k::F_REF_RAW == 0 && self.kids(p).first() == Some(&cur) => {
                        cur = p;
                        found_ref = true;
                        break;
                    }
                    _ => return false,
                }
                cur = p;
            }
            if !found_ref {
                return false;
            }
        } else if self.fl(cur) & k::F_REF_RAW != 0 {
            return false;
        }
        // Phase 2: walk up from the extending `&` / `&mut` through extending value expressions to `self.let_init`.
        for _ in 0..64 {
            if cur == self.let_init {
                return true;
            }
            let p = self.tb.body.parent[cur as usize];
            if p == concorde_check::ast::NONE {
                return false;
            }
            match self.kind(p) {
                k::E_PAREN
                | k::E_TUPLE
                | k::E_ARRAY
                | k::E_REPEAT
                | k::E_RANGE
                | k::E_STRUCT
                | k::E_FIELD_INIT
                | k::E_CAST
                | k::STMT_EXPR => {}
                k::E_REF => {
                    if self.fl(p) & k::F_REF_RAW != 0 {
                        return false;
                    }
                }
                k::E_BLOCK => {
                    if self.fl(p) & (k::F_ASYNC | k::F_GEN) != 0 {
                        return false;
                    }
                    let last = self
                        .tb
                        .body
                        .kid_list(p)
                        .into_iter()
                        .rfind(|&c| !matches!(self.kind(c), k::LIFETIME | k::ATTR));
                    if last != Some(cur) {
                        return false;
                    }
                }
                k::E_IF => {
                    let kids = self.kids(p);
                    let has_else = self.fl(p) & k::F_HAS_ELSE != 0;
                    let is_branch = kids
                        .iter()
                        .position(|&c| c == cur)
                        .is_some_and(|i| i % 2 == 1 || (has_else && i + 1 == kids.len()));
                    if !is_branch {
                        return false;
                    }
                }
                k::ARM => {
                    if self.kids(p).last() != Some(&cur) {
                        return false;
                    }
                }
                k::E_MATCH => {
                    if self.kind(cur) != k::ARM {
                        return false;
                    }
                }
                k::E_CALL => {
                    let Some(&callee) = self.tb.body.kid_list(p).first() else { return false };
                    let r = self.tb.body.res[callee as usize];
                    let chosen = self.tb.callee.get(&callee).or_else(|| self.tb.callee.get(&p)).map(|c| c.0);
                    let ct = self.cx.tys.ent(self.nty(callee));
                    let def = chosen
                        .or_else(|| (ct[0] == tk::FN_DEF).then_some(ct[1]))
                        .or_else(|| {
                            (concorde_resolve::consts::res::class(r) == concorde_resolve::consts::res::DEF
                                && self.tb.body.rest[callee as usize] & concorde_resolve::consts::pf::REST_MASK == 0)
                                .then(|| concorde_resolve::consts::res::payload(r))
                        });
                    let is_ctor = (concorde_resolve::consts::res::class(r)
                        == concorde_resolve::consts::res::SELF_CTOR
                        && chosen.is_none())
                        || def.is_some_and(|d| matches!(self.cx.w.kind(d), dk::STRUCT | dk::VARIANT));
                    if !is_ctor {
                        return false;
                    }
                }
                _ => return false,
            }
            cur = p;
        }
        false
    }

    fn add_temp_loan(&mut self, ty: u32, kind: TempKind, mutable: bool, two_phase: Option<u32>, node: u32, t: u32) {
        let tmp = self.add_temp_local(ty, kind);
        match kind {
            TempKind::Stmt => self.stmt_temps.push(tmp),
            _ => self.declare(tmp),
        }
        let id = self.place_id(&Place::local(tmp));
        let loan = self.ir.loans.len() as u32;
        self.ir.loans.push(Loan {
            place: id,
            mutable,
            two_phase: two_phase.is_some(),
            node,
            slot: Ir::slot(t, TOP),
        });
        self.pt(op::LOAN, loan, 0, node);
        if let Some(call) = two_phase {
            self.pending.push((loan, call));
        }
    }

    /// What a new reference `t` to place `p` holds: a borrow of owned data holds the data's loans; a reborrow
    /// through references holds the regions of its supporting prefixes (NLL): the references dereferenced, from the
    /// last one back, stopping after the first shared one. A mutable borrow writes back into where the data's regions
    /// live (invariance).
    fn reborrow_flows(&mut self, p: &Place, t: u32, mutable: bool) {
        let mut derefs = [0usize; MAX_PROJS];
        let mut n_derefs = 0usize;
        for (i, x) in p.projs.iter().enumerate() {
            if matches!(x, Proj::Deref(Ptr::Shared | Ptr::Mut | Ptr::Raw { .. })) {
                derefs[n_derefs] = i;
                n_derefs += 1;
            }
        }
        if n_derefs == 0 {
            let v = self.root_val(p);
            self.flow(v, ALL, t, INNER);
            if mutable {
                self.flow(t, INNER, v, ALL);
            }
            return;
        }
        let last = derefs[n_derefs - 1];
        let slots = self.place_slots(&p.prefix(last));
        for &s in slots.tops() {
            self.edge(s, Ir::slot(t, TOP));
        }
        for &s in slots.inners() {
            self.edge(s, Ir::slot(t, INNER));
            if mutable {
                self.edge(Ir::slot(t, INNER), s);
            }
        }
        for &d in derefs[..n_derefs].iter().rev() {
            if matches!(p.projs[d], Proj::Deref(Ptr::Shared)) {
                break;
            }
            let slots = self.place_slots(&p.prefix(d));
            for &s in slots.tops() {
                self.edge(s, Ir::slot(t, TOP));
            }
        }
    }

    /// E0596 / E0594: a mutable borrow of (or an assignment to) a place that is not mutable.
    pub fn check_mutable(&mut self, p: &Place, node: u32, borrow: bool) {
        let Root::Local(l) = p.root else { return };
        let mut m = self.ir.locals[l as usize].mutable;
        let mut behind_shared = false;
        for x in p.projs.iter() {
            match x {
                Proj::Deref(Ptr::Shared) => {
                    m = false;
                    behind_shared = true;
                }
                Proj::Deref(Ptr::Mut) | Proj::Deref(Ptr::Raw { mutable: true }) => {
                    m = true;
                    behind_shared = false;
                }
                Proj::Deref(Ptr::Raw { mutable: false }) => {
                    m = false;
                    behind_shared = true;
                }
                _ => {}
            }
        }
        if m {
            return;
        }
        // An assignment to a whole local is E0384's (a second assignment), not this.
        if !borrow && p.projs.is_empty() {
            return;
        }
        let (code, what) = if borrow { (596, "borrow as mutable") } else { (594, "assign to") };
        let why = if behind_shared { "it is behind a `&` reference" } else { "it is not declared as mutable" };
        let subject = self.ir.locals[l as usize].node;
        self.errors.push(crate::Error { code, node, msg: format!("cannot {what} this place, as {why}"), subject });
    }

    /// Activates the two-phase loans reserved for call `call`.
    pub fn activate(&mut self, call: u32) {
        let mut i = 0;
        while i < self.pending.len() {
            if self.pending[i].1 == call {
                let (loan, _) = self.pending.swap_remove(i);
                self.pt(op::ACTIVATE, loan, 0, call);
            } else {
                i += 1;
            }
        }
    }

    // ---- scopes

    pub fn push_scope(&mut self) {
        self.scope_marks.push(self.scope_locals.len());
    }

    /// The number of open scopes.
    pub fn depth(&self) -> usize {
        self.scope_marks.len()
    }

    pub fn declare(&mut self, l: u32) {
        if self.super_let && self.scope_marks.len() > 2 {
            let pos = *self.scope_marks.last().unwrap();
            self.scope_locals.insert(pos, l);
            *self.scope_marks.last_mut().unwrap() += 1;
        } else if !self.scope_marks.is_empty() {
            self.scope_locals.push(l);
        }
    }

    /// Ends the innermost scope: its locals die (latest first).
    pub fn pop_scope(&mut self, node: u32) {
        let m = self.scope_marks.pop().unwrap_or(self.scope_locals.len());
        self.kill_from(m, node);
        self.scope_locals.truncate(m);
    }

    /// The locals of `scope_locals[from..]` die, latest first.
    fn kill_from(&mut self, from: usize, node: u32) {
        for i in (from..self.scope_locals.len()).rev() {
            let l = self.scope_locals[i];
            // Its drop uses what it borrows (a guard, a struct with `Drop` and lifetimes).
            let loc = &self.ir.locals[l as usize];
            let (v, ty, moved) = (loc.val, loc.ty, loc.moved);
            if v != NONE && !moved && self.cx.tys.drop_uses(ty, 0) {
                self.use_val(v, node);
            }
            self.pt(op::DEAD, l, 0, node);
            let v = self.ir.locals[l as usize].val;
            self.def_val(v, node);
        }
    }

    /// The locals of every scope deeper than `depth` die (a jump out of them).
    pub fn kill_scopes_above(&mut self, depth: usize, node: u32) {
        let from = self.scope_marks.get(depth).copied().unwrap_or(self.scope_locals.len());
        self.kill_from(from, node);
    }

    pub fn push_stmt_temps(&mut self) {
        self.stmt_marks.push(self.stmt_temps.len());
    }

    pub fn pop_stmt_temps(&mut self, node: u32) {
        let m = self.stmt_marks.pop().unwrap_or(self.stmt_temps.len());
        for i in (m..self.stmt_temps.len()).rev() {
            let l = self.stmt_temps[i];
            self.pt(op::DEAD, l, 0, node);
        }
        self.stmt_temps.truncate(m);
    }

    pub fn kill_open_stmt_temps(&mut self, node: u32) {
        for i in (0..self.stmt_temps.len()).rev() {
            let l = self.stmt_temps[i];
            self.pt(op::DEAD, l, 0, node);
        }
    }

    // ---- the body

    fn body(&mut self) -> Result<(), Gave> {
        let b = &self.tb.body;
        if b.is_empty() {
            return Err("empty body");
        }
        let entry = self.new_block();
        self.ir.exit = self.new_block();
        self.enter(entry);
        let ret_ty = self.tb.ret;
        let ret = self.add_local(NONE, ret_ty, true, false);
        self.ir.ret_val = self.ir.locals[ret as usize].val;
        self.push_scope();
        // Node 0 is the owner, then the parameter list, then the body block.
        let kids = self.tb.body.kid_list(0);
        let mut body_expr = None;
        let mut pi = 0usize;
        for &c in &kids {
            match self.tb.body.kind[c as usize] {
                k::PARAMS => {
                    for p in self.tb.body.kid_list(c) {
                        self.param(p, pi)?;
                        pi += 1;
                    }
                }
                _ => body_expr = Some(c),
            }
        }
        let Some(e) = body_expr else { return Err("no body expression") };
        let v = self.val_node(e)?;
        if self.reachable {
            let rv = self.ir.ret_val;
            self.def_val(rv, e);
            self.use_val(v, e);
            self.flow(v, TOP, rv, TOP);
            self.flow(v, INNER, rv, INNER);
        }
        self.goto(self.ir.exit);
        // The exit: every local dies, the return place and the parameters are used (their regions outlive the body).
        self.cur = self.ir.exit;
        self.reachable = true;
        self.kill_from(0, 0);
        let rv = self.ir.ret_val;
        self.use_val(rv, 0);
        for i in 0..self.ir.param_vals.len() {
            let pv = self.ir.param_vals[i];
            self.use_val(pv, 0);
        }
        Ok(())
    }

    /// Parameter `p` (a `PARAM` or `SELF_PARAM` node): its pattern binds the incoming value.
    fn param(&mut self, p: u32, _i: usize) -> Result<(), Gave> {
        let kd = self.tb.body.kind[p as usize];
        let pat = match kd {
            k::PARAM => self.tb.body.kid_list(p).into_iter().find(|&c| is_pat(self.tb.body.kind[c as usize])),
            _ => Some(p),
        };
        let Some(pat) = pat else { return Ok(()) };
        let ty = self.tb.pexp.get(pat as usize).copied().filter(|&t| t != 0).unwrap_or(self.tb.ty[pat as usize]);
        let v = self.val_for(ty);
        if v != NONE {
            self.ir.param_vals.push(v);
        }
        let tmp = self.add_local(NONE, ty, true, true);
        self.ir.locals[tmp as usize].val = v;
        let path = self.ir.locals[tmp as usize].path;
        self.pt(op::INIT, path, 0, p);
        let place = Place::local(tmp);
        self.bind_pat(pat, Op::place(place, ty), true)?;
        Ok(())
    }
}

/// Whether `kd` is a pattern kind.
pub(crate) fn is_pat(kd: u16) -> bool {
    (k::PAT_WILD..=k::PAT_CONST).contains(&kd)
}
