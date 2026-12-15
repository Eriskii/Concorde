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
use std::sync::Mutex;

/// The bodies flattened ahead.
#[derive(Default)]
pub struct PreFlat {
    /// (owner node, leaf) -> slot (an Fx map: `prepare_flat` looks up every body, 54k on the std graph).
    index: concorde_cpu::FxMap<(u32, u32), u32>,
    /// A slot's flattened body (`Some(None)`: flattening failed), taken once.
    slots: Vec<Mutex<Option<Option<Body>>>>,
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
        let mut leaves: Vec<u32> = match from {
            Some(c) => ex.body_root.keys().copied().filter(|&l| ex.crate_of(l) >= c).collect(),
            None => ex.body_root.keys().copied().collect(),
        };
        leaves.sort_unstable();
        let pairs: Vec<(u32, u32)> = leaves
            .into_iter()
            .filter_map(|leaf| {
                let owner = a.parent[leaf as usize];
                let kind = a.kind(leaf as usize);
                let ok = owner != NONE
                    && matches!(kind, k::FN_BODY | k::CONST_INIT)
                    && matches!(a.kind(owner as usize), k::FN | k::CONST | k::STATIC)
                    && a.children(owner as usize).find(|&c| a.kind(c) == kind) == Some(leaf as usize);
                ok.then_some((owner, leaf))
            })
            .collect();
        let flat = par_map_threads(&pairs, threads, |&(owner, leaf)| flatten_leaf(ex, owner, leaf, NONE));
        let mut index =
            concorde_cpu::FxMap::with_capacity_and_hasher(pairs.len().saturating_add(pairs.len() >> 2), Default::default());
        for (i, &p) in pairs.iter().enumerate() {
            index.insert(p, i as u32);
        }
        let slots = flat.into_iter().map(|b| Mutex::new(Some(b))).collect();
        let check = std::env::var_os("CONCORDE_EARLY_FLATTEN").is_some_and(|v| v == "check");
        PreFlat { index, slots, ms: t.elapsed().as_secs_f64() * 1e3, check, ..Default::default() }
    }

    /// The body of `leaf` under `owner`, flattened ahead (`None` if it was not, or was taken already), for `def`.
    pub fn take(&self, owner: u32, leaf: u32, def: u32) -> Option<Option<Body>> {
        use std::sync::atomic::Ordering::Relaxed;
        let got = self.index.get(&(owner, leaf)).and_then(|&i| self.slots[i as usize].lock().unwrap().take());
        (if got.is_some() { &self.taken } else { &self.missed }).fetch_add(1, Relaxed);
        let mut b = got?;
        if let Some(b) = b.as_mut() {
            b.def = def;
        }
        Some(b)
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
