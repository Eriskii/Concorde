//! Build-wide 64-stripe goal cache shared across all `Tcx` clones (check workers + lowering shards).
//!
//! Only canonical goals whose input types/env and output types lie strictly inside the frozen immutable base `Tcx`
//! (`t < base_ents.len()`, `l <= base_pool.len()`) are stored here, keyed by `(world_ptr, env_ptr, w0, env, krate,
//! canon_elems)` so IDs need zero translation and determinism + crate-visibility isolation (`cur_krate`) are 100%
//! preserved.

use super::goal::Answer;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::sync::RwLock;
use std::sync::atomic::{AtomicUsize, Ordering};

const STRIPES: usize = 64;
/// Per-stripe cap (64 * 16,384 = 1,048,576 entries max) to bound memory on 380+ crate builds.
const MAX_PER_STRIPE: usize = 16_384;

/// Canonical lookup key for a base-only goal (`len <= 4` canonical argument elements).
#[derive(Clone, Copy, PartialEq, Eq)]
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

/// Pre-hashed wrapper so each `get`/`insert` computes the 64-bit hash once (used for both stripe selection and
/// `HashMap` lookup via `IdHasher`).
#[derive(Clone, Copy)]
struct HashedKey {
    hash: u64,
    key: SharedKey,
}

impl PartialEq for HashedKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash && self.key == other.key
    }
}

impl Eq for HashedKey {}

impl Hash for HashedKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}

#[derive(Default)]
struct IdHasher(u64);

impl Hasher for IdHasher {
    #[inline]
    fn write(&mut self, _bytes: &[u8]) {
        unreachable!("IdHasher only hashes u64")
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = i;
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

type IdMap<K, V> = HashMap<K, V, BuildHasherDefault<IdHasher>>;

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

/// One stripe per Apple Silicon 128-byte cache line (avoids false sharing across worker cores).
#[repr(align(128))]
struct Stripe {
    len: AtomicUsize,
    map: RwLock<IdMap<HashedKey, SharedEntry>>,
}

impl Default for Stripe {
    fn default() -> Self {
        Stripe { len: AtomicUsize::new(0), map: RwLock::new(IdMap::default()) }
    }
}

pub(crate) struct SharedGoalCache {
    count: AtomicUsize,
    stripes: Box<[Stripe]>,
}

impl SharedGoalCache {
    pub(crate) fn new() -> Self {
        let mut v = Vec::with_capacity(STRIPES);
        for _ in 0..STRIPES {
            v.push(Stripe::default());
        }
        SharedGoalCache { count: AtomicUsize::new(0), stripes: v.into_boxed_slice() }
    }

    /// Full 64-bit hash computed once per lookup/insert; bits 26..32 select the stripe while low bits (H1 bucket)
    /// and top 7 bits (H2 tag) remain independent for `HashMap`.
    #[inline]
    fn hash_key(key: &SharedKey) -> u64 {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        let mix = |h: u64, x: u64| (h.rotate_left(5) ^ x).wrapping_mul(K);
        let mut h = 0x9E37_79B9_7F4A_7C15u64;
        h = mix(h, key.world as u64);
        h = mix(h, key.env_ptr as u64);
        h = mix(h, key.w0 as u64 | ((key.env as u64) << 32));
        h = mix(h, key.krate as u64 | ((key.len as u64) << 32));
        h = mix(h, key.elems[0] as u64 | ((key.elems[1] as u64) << 32));
        h = mix(h, key.elems[2] as u64 | ((key.elems[3] as u64) << 32));
        h ^= h >> 32;
        h.wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }

    #[inline]
    fn stripe_idx(hash: u64) -> usize {
        ((hash >> 26) as usize) & (STRIPES - 1)
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.count.load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn get(&self, key: &SharedKey) -> Option<SharedEntry> {
        if self.count.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let hash = Self::hash_key(key);
        let s = &self.stripes[Self::stripe_idx(hash)];
        if s.len.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let g = s.map.read().unwrap_or_else(|e| e.into_inner());
        g.get(&HashedKey { hash, key: *key }).copied()
    }

    #[inline]
    pub(crate) fn insert(&self, key: SharedKey, entry: SharedEntry) {
        let hash = Self::hash_key(&key);
        let s = &self.stripes[Self::stripe_idx(hash)];
        if s.len.load(Ordering::Relaxed) >= MAX_PER_STRIPE {
            return;
        }
        let mut g = s.map.write().unwrap_or_else(|e| e.into_inner());
        let prev = g.len();
        if prev < MAX_PER_STRIPE {
            g.entry(HashedKey { hash, key }).or_insert(entry);
            if g.len() != prev {
                s.len.store(g.len(), Ordering::Relaxed);
                self.count.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}
