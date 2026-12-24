//! Bodies flattened ahead of preparation, while the front's last stages run (`concorde_front::run_with`): from the end
//! of the front's bodies step the expander is final, and the splice (one thread), resolve, body paths and collect
//! (mostly the GPU) leave the other cores idle for about 45 ms. Flattening needs only the expander, so every parsed
//! body leaf of a fn, const or static is flattened then, keyed by (owner node, leaf), with its def left unset;
//! `prepare_batch` takes each body it picks from here (setting the def) and flattens only what is missing. The result is
//! the same body either way (`flatten_fn` / `flatten_const` are functions of the expander, and preparation appends to
//! the expander only for bodies the front did not parse). `CONCORDE_EARLY_FLATTEN=0` turns it off; `=check` also
//! flattens every taken body again and fails on a difference.

use super::flatten::{flatten_const, flatten_fn};
use super::par_map_threads;
use crate::ast::{Body, NONE, k};
use concorde_expand::driver::Expander;
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, Ordering};

/// One-shot lock-free slot holding a pre-flattened body (`Some(None)`: flattening failed).
struct Slot {
    taken: AtomicBool,
    val: UnsafeCell<Option<Option<Body>>>,
}

// SAFETY: `taken.swap(true, Acquire)` guarantees at most one thread ever mutates `val`, and `PreFlat` is populated
// before being shared across threads.
unsafe impl Sync for Slot {}

impl Slot {
    fn new(b: Option<Body>) -> Slot {
        Slot { taken: AtomicBool::new(false), val: UnsafeCell::new(Some(b)) }
    }

    #[inline]
    fn take(&self) -> Option<Option<Body>> {
        if self.taken.swap(true, Ordering::Acquire) {
            return None;
        }
        // SAFETY: we are the unique thread whose `swap` returned `false`.
        unsafe { (*self.val.get()).take() }
    }
}

/// The bodies flattened ahead.
#[derive(Default)]
pub struct PreFlat {
    /// (owner node, leaf) -> slot (an Fx map: `prepare_flat` looks up every body, 54k on the std graph).
    index: concorde_cpu::FxMap<(u32, u32), u32>,
    /// A slot's flattened body (`Some(None)`: flattening failed), taken once.
    slots: Vec<Slot>,
    /// Wall ms of `build`.
    pub ms: f64,
    pub check: bool,
    /// Bodies taken by `prepare_batch`, and picks it had to flatten itself.
    pub taken: std::sync::atomic::AtomicUsize,
    pub missed: std::sync::atomic::AtomicUsize,
}

/// Whether bodies are flattened ahead (`CONCORDE_EARLY_FLATTEN`, on unless `0`).
pub fn enabled() -> bool {
    std::env::var_os("CONCORDE_EARLY_FLATTEN").is_none_or(|v| v != "0")
}

impl PreFlat {
    /// Flattens every parsed body leaf of a fn, const or static of `ex` on `threads` threads: a leaf that is its owner's
    /// first child of its kind, as `prepare_batch` picks them.
    pub fn build(ex: &Expander, threads: usize) -> PreFlat {
        PreFlat::build_from(ex, threads, None)
    }

    /// `build`, with `from` only the bodies of the crates from that expander id on (a program whose world it shares with
    /// its macro host prepares only its own crates' bodies: the host's check typed the others).
    pub fn build_from(ex: &Expander, threads: usize, from: Option<u16>) -> PreFlat {
        let t = std::time::Instant::now();
        let a = &ex.arena;
        let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(if from.is_some() { 256 } else { ex.body_root.len() });
        for &leaf in ex.body_root.keys() {
            let kind = a.kind(leaf as usize);
            if !matches!(kind, k::FN_BODY | k::CONST_INIT) {
                continue;
            }
            if let Some(c) = from
                && ex.crate_of(leaf) < c
            {
                continue;
            }
            let owner = a.parent[leaf as usize];
            if owner != NONE
                && matches!(a.kind(owner as usize), k::FN | k::CONST | k::STATIC | k::FIELD)
                && a.children(owner as usize).find(|&c| a.kind(c) == kind) == Some(leaf as usize)
            {
                pairs.push((owner, leaf));
            }
        }
        pairs.sort_unstable_by_key(|&(_, leaf)| leaf);
        let build_index = |pairs: &[(u32, u32)]| {
            let mut index = concorde_cpu::FxMap::with_capacity_and_hasher(
                pairs.len().saturating_add(pairs.len() >> 2),
                Default::default(),
            );
            for (i, &p) in pairs.iter().enumerate() {
                index.insert(p, i as u32);
            }
            index
        };
        let (flat, index) = if pairs.len() >= 1024 && threads > 1 {
            let pairs_ref = pairs.as_slice();
            std::thread::scope(|sc| {
                let h = sc.spawn(move || build_index(pairs_ref));
                let flat = par_map_threads(pairs_ref, threads, |&(owner, leaf)| flatten_leaf(ex, owner, leaf, NONE));
                (flat, h.join().expect("PreFlat index thread"))
            })
        } else {
            let flat = par_map_threads(&pairs, threads, |&(owner, leaf)| flatten_leaf(ex, owner, leaf, NONE));
            let index = build_index(&pairs);
            (flat, index)
        };
        let slots = flat.into_iter().map(Slot::new).collect();
        let check = std::env::var_os("CONCORDE_EARLY_FLATTEN").is_some_and(|v| v == "check");
        PreFlat { index, slots, ms: t.elapsed().as_secs_f64() * 1e3, check, ..Default::default() }
    }

    /// The body of `leaf` under `owner`, flattened ahead (`None` if it was not, or was taken already), for `def`.
    pub fn take(&self, owner: u32, leaf: u32, def: u32) -> Option<Option<Body>> {
        let got = self.take_uncounted(owner, leaf, def);
        (if got.is_some() { &self.taken } else { &self.missed }).fetch_add(1, Ordering::Relaxed);
        got
    }

    /// Like [`PreFlat::take`], without updating the shared atomic counters (for parallel callers that batch counter
    /// updates per block via [`PreFlat::record_counts`]).
    #[inline]
    pub(super) fn take_uncounted(&self, owner: u32, leaf: u32, def: u32) -> Option<Option<Body>> {
        let mut b = self.index.get(&(owner, leaf)).and_then(|&i| self.slots[i as usize].take())?;
        if let Some(b) = b.as_mut() {
            b.def = def;
        }
        Some(b)
    }

    /// Adds batched per-block `taken` / `missed` counts to the shared counters once per block.
    #[inline]
    pub(super) fn record_counts(&self, taken: usize, missed: usize) {
        if taken > 0 {
            self.taken.fetch_add(taken, Ordering::Relaxed);
        }
        if missed > 0 {
            self.missed.fetch_add(missed, Ordering::Relaxed);
        }
    }

    /// How many bodies were flattened ahead.
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
}

/// `flatten_fn` or `flatten_const`, by the leaf's kind (as `prepare_batch` chooses them by the def's kind: a fn's leaf is
/// its `FN_BODY`, a const's or static's its `CONST_INIT`).
pub fn flatten_leaf(ex: &Expander, owner: u32, leaf: u32, def: u32) -> Option<Body> {
    if ex.arena.kind(leaf as usize) == k::CONST_INIT {
        flatten_const(ex, owner, leaf, def)
    } else {
        flatten_fn(ex, owner, leaf, def)
    }
}

/// Whether two flattened bodies are equal, column by column (`CONCORDE_EARLY_FLATTEN=check`).
pub fn same(x: &Body, y: &Body) -> bool {
    x.def == y.def
        && x.ret_override == y.ret_override
        && x.sig_len == y.sig_len
        && x.kind == y.kind
        && x.flags == y.flags
        && x.payload == y.payload
        && x.size == y.size
        && x.parent == y.parent
        && x.span == y.span
        && x.tok == y.tok
        && x.res == y.res
        && x.rest == y.rest
        && x.lit == y.lit
        && x.suffix == y.suffix
        && x.litval == y.litval
        && x.alias == y.alias
        && x.old == y.old
        && x.n_items == y.n_items
        && x.n_unexpanded == y.n_unexpanded
        && x.lits == y.lits
        && x.wk == y.wk
}

#[cfg(test)]
mod tests {
    use super::{PreFlat, Slot};
    use crate::ast::Body;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn lock_free_slot_take_is_one_shot_under_contention() {
        let n = 256usize;
        let mut index = concorde_cpu::FxMap::default();
        let mut slots = Vec::with_capacity(n);
        for i in 0..n as u32 {
            index.insert((i, i + 1000), i);
            let b = Body { sig_len: i, ..Default::default() };
            slots.push(Slot::new(if i % 5 == 0 { None } else { Some(b) }));
        }
        let pf = PreFlat { index, slots, ..Default::default() };

        // 4 threads race to claim every slot; each slot must be won strictly once with `def` stamped.
        let wins: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
        std::thread::scope(|sc| {
            for _ in 0..4 {
                sc.spawn(|| {
                    let (mut t, mut m) = (0usize, 0usize);
                    for i in 0..n as u32 {
                        match pf.take_uncounted(i, i + 1000, i + 5000) {
                            Some(got) => {
                                t += 1;
                                wins[i as usize].fetch_add(1, Ordering::Relaxed);
                                if i % 5 == 0 {
                                    assert!(got.is_none());
                                } else {
                                    let b = got.expect("body present");
                                    assert_eq!(b.def, i + 5000);
                                    assert_eq!(b.sig_len, i);
                                }
                            }
                            None => m += 1,
                        }
                    }
                    pf.record_counts(t, m);
                });
            }
        });

        for (i, w) in wins.iter().enumerate() {
            assert_eq!(w.load(Ordering::Relaxed), 1, "slot {i} must be taken strictly once");
        }
        assert_eq!(pf.taken.load(Ordering::Relaxed), n);
        assert_eq!(pf.missed.load(Ordering::Relaxed), n * 3);
        assert!(pf.take(0, 1000, 99).is_none());
        assert_eq!(pf.missed.load(Ordering::Relaxed), n * 3 + 1);
    }
}
