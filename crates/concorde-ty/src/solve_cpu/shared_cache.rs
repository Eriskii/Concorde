//! Build-wide 64-stripe goal cache shared across all `Tcx` clones (check workers + lowering shards).
//!
//! Only canonical goals whose input types/env and output types lie strictly inside the frozen immutable base `Tcx`
//! (`t < base_ents.len()`, `l <= base_pool.len()`) are stored here, keyed by `(world_ptr, env_ptr, w0, env, krate,
//! canon_elems)` so IDs need zero translation and determinism + crate-visibility isolation (`cur_krate`) are 100%
//! preserved.

use super::goal::Answer;
use super::tcx::FxMap;
use std::hash::{Hash, Hasher};
use std::sync::RwLock;

const STRIPES: usize = 64;
/// Per-stripe cap (64 * 16,384 = 1,048,576 entries max) to bound memory on 380+ crate builds.
const MAX_PER_STRIPE: usize = 16_384;

/// Canonical lookup key for a base-only goal (`len <= 4` canonical argument elements).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct SharedKey {
    pub world: usize,
    /// `0` when `env == 0` (empty env), else `table.envs.as_ptr() as usize`.
    pub env_ptr: usize,
    pub w0: u32,
    pub env: u32,
    /// `cur_krate.unwrap_or(u32::MAX)` so crate-scoped impl visibility never leaks across crates.
    pub krate: u32,
    pub len: u32,
    pub elems: [u32; 4],
}

/// Cached answer. When `args_inline_len != u8::MAX` (resp. `binds_inline_len != u8::MAX`), `ans.args` (resp.
/// `ans.binds`) was a worker-local list whose elements are all base types and is re-interned from the inline slice on
/// hit.
#[derive(Clone, Copy)]
pub(crate) struct SharedEntry {
    pub ans: Answer,
    pub taint: u32,
    pub args_inline: [u32; 4],
    pub args_inline_len: u8,
    pub binds_inline: [u32; 4],
    pub binds_inline_len: u8,
}

#[repr(align(64))]
struct Stripe(RwLock<FxMap<SharedKey, SharedEntry>>);

impl Default for Stripe {
    fn default() -> Self {
        Stripe(RwLock::new(FxMap::default()))
    }
}

pub(crate) struct SharedGoalCache {
    stripes: Box<[Stripe]>,
}

impl SharedGoalCache {
    pub(crate) fn new() -> Self {
        let mut v = Vec::with_capacity(STRIPES);
        for _ in 0..STRIPES {
            v.push(Stripe::default());
        }
        SharedGoalCache { stripes: v.into_boxed_slice() }
    }

    #[inline]
    fn stripe_idx(key: &SharedKey) -> usize {
        let mut h = concorde_cpu::Fx::default();
        key.hash(&mut h);
        let x = h.finish();
        ((x ^ (x >> 32)) as usize) & (STRIPES - 1)
    }

    #[inline]
    pub(crate) fn get(&self, key: &SharedKey) -> Option<SharedEntry> {
        let s = &self.stripes[Self::stripe_idx(key)];
        let g = s.0.read().unwrap_or_else(|e| e.into_inner());
        g.get(key).copied()
    }

    #[inline]
    pub(crate) fn insert(&self, key: SharedKey, entry: SharedEntry) {
        let s = &self.stripes[Self::stripe_idx(&key)];
        let mut g = s.0.write().unwrap_or_else(|e| e.into_inner());
        if g.len() < MAX_PER_STRIPE {
            g.entry(key).or_insert(entry);
        }
    }
}
