//! Build-wide lock-free write-once goal cache shared across all frozen `Tcx` clones (check workers + lowering shards).
//!
//! Only canonical goals whose input types/env and output types lie strictly inside the frozen immutable base `Tcx`
//! (`t < base_ents.len()`, `l <= base_pool.len()`) are stored here, keyed by `(world_ptr, env_ptr, w0, env, krate,
//! canon_elems)` so IDs need zero translation and determinism + crate-visibility isolation (`cur_krate`) are 100%
//! preserved.
//!
//! Uses a lazily allocated `65_536`-slot 128-byte cache-line-aligned open-addressed table (`OnceLock<Box<[Slot]>>`,
//! `alloc_zeroed`, zero physical RAM for untouched pages / unused caches) with a strictly monotonic `0 -> 1 -> 2`
//! (`EMPTY -> CLAIMED -> READY`) `Acquire`/`Release` state machine — zero `RwLock` atomic RMWs on `get()`, zero global
//! counter cache-line bouncing, and zero `HashMap` resizes under 16-core contention.

use super::goal::Answer;
use std::alloc::{Layout, alloc_zeroed, handle_alloc_error};
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

const SLOTS: usize = 65_536;
const SLOT_MASK: usize = SLOTS - 1;
const MAX_PROBE: usize = 8;

const EMPTY: u8 = 0;
const CLAIMED: u8 = 1;
const READY: u8 = 2;

/// Canonical lookup key for a base-only goal (`len <= 4` canonical argument elements).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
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
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct SharedEntry {
    pub ans: Answer,
    pub taint: u32,
    pub args_inline: [u32; 4],
    pub args_inline_len: u8,
    pub binds_inline: [u32; 4],
    pub binds_inline_len: u8,
}

/// One write-once cache slot sized and aligned to exactly one 128-byte Apple Silicon cache line.
#[repr(align(128))]
struct Slot {
    state: AtomicU8,
    hash: UnsafeCell<u64>,
    key: UnsafeCell<MaybeUninit<SharedKey>>,
    entry: UnsafeCell<MaybeUninit<SharedEntry>>,
}

const _: () = {
    assert!(std::mem::size_of::<Slot>() == 128);
    assert!(!std::mem::needs_drop::<Slot>());
};

fn alloc_slots() -> Box<[Slot]> {
    let layout = Layout::array::<Slot>(SLOTS).expect("SharedGoalCache layout overflow");
    // SAFETY: `Slot` is valid when zero-initialized (`AtomicU8(EMPTY)`, `u64(0)`, `MaybeUninit`).
    let ptr = unsafe { alloc_zeroed(layout) as *mut Slot };
    if ptr.is_null() {
        handle_alloc_error(layout);
    }
    let slice = std::ptr::slice_from_raw_parts_mut(ptr, SLOTS);
    // SAFETY: `ptr` was allocated with the global allocator matching `Box<[Slot]>`'s `Layout::array::<Slot>(SLOTS)`.
    unsafe { Box::from_raw(slice) }
}

pub(crate) struct SharedGoalCache {
    slots: OnceLock<Box<[Slot]>>,
}

// SAFETY: Every `UnsafeCell` inside `Slot` is written strictly once by the unique thread winning `EMPTY -> CLAIMED`
// CAS and published with `Release` (`CLAIMED -> READY`); readers observe payloads only after an `Acquire` load of
// `READY`.
unsafe impl Send for SharedGoalCache {}
unsafe impl Sync for SharedGoalCache {}

impl SharedGoalCache {
    pub(crate) fn new() -> Self {
        SharedGoalCache { slots: OnceLock::new() }
    }

    /// Full 64-bit hash with avalanche across both low bucket bits and full tag bits.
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
        h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^ (h >> 29)
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        match self.slots.get() {
            None => 0,
            Some(slots) => slots.iter().filter(|s| s.state.load(Ordering::Acquire) == READY).count(),
        }
    }

    #[inline]
    pub(crate) fn get(&self, key: &SharedKey) -> Option<SharedEntry> {
        let slots = self.slots.get()?;
        let hash = Self::hash_key(key);
        let base = (hash as usize) & SLOT_MASK;
        for d in 0..MAX_PROBE {
            let slot = &slots[(base + d) & SLOT_MASK];
            let st = slot.state.load(Ordering::Acquire);
            if st == READY {
                // SAFETY: `Acquire` load of `READY` synchronizes-with writer's `Release` store; payload is immutable.
                unsafe {
                    if *slot.hash.get() == hash && (*slot.key.get()).assume_init_ref() == key {
                        return Some((*slot.entry.get()).assume_init_read());
                    }
                }
            } else if st == EMPTY {
                return None;
            }
        }
        None
    }

    #[inline]
    pub(crate) fn insert(&self, key: SharedKey, entry: SharedEntry) {
        let slots = self.slots.get_or_init(alloc_slots);
        let hash = Self::hash_key(&key);
        let base = (hash as usize) & SLOT_MASK;
        for d in 0..MAX_PROBE {
            let slot = &slots[(base + d) & SLOT_MASK];
            let mut st = slot.state.load(Ordering::Acquire);
            if st == CLAIMED {
                // Bounded spin (~nanoseconds) while another core writes 120 bytes into this cache line so concurrent
                // inserts of the same hot key deduplicate instead of consuming extra probe slots.
                for _ in 0..64 {
                    std::hint::spin_loop();
                    st = slot.state.load(Ordering::Acquire);
                    if st != CLAIMED {
                        break;
                    }
                }
            }
            if st == READY {
                // SAFETY: `Acquire` load of `READY` guarantees immutable initialized payload.
                unsafe {
                    if *slot.hash.get() == hash && (*slot.key.get()).assume_init_ref() == &key {
                        return;
                    }
                }
                continue;
            }
            if st == EMPTY {
                match slot.state.compare_exchange(EMPTY, CLAIMED, Ordering::AcqRel, Ordering::Acquire) {
                    Ok(_) => {
                        // SAFETY: Winning `EMPTY -> CLAIMED` grants exclusive write access before `Release` `READY`.
                        unsafe {
                            *slot.hash.get() = hash;
                            (*slot.key.get()).write(key);
                            (*slot.entry.get()).write(entry);
                        }
                        slot.state.store(READY, Ordering::Release);
                        return;
                    }
                    Err(mut cur) => {
                        if cur == CLAIMED {
                            for _ in 0..64 {
                                std::hint::spin_loop();
                                cur = slot.state.load(Ordering::Acquire);
                                if cur != CLAIMED {
                                    break;
                                }
                            }
                        }
                        if cur == READY {
                            // SAFETY: `Acquire` load of `READY` guarantees immutable initialized payload.
                            unsafe {
                                if *slot.hash.get() == hash && (*slot.key.get()).assume_init_ref() == &key {
                                    return;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solve_cpu::goal::{CandKind, Status, Why};
    use std::sync::Arc;

    fn mk_key(i: u32) -> SharedKey {
        SharedKey {
            world: 0x1000_0000,
            env_ptr: 0x2000_0000,
            w0: (1 << 24) | (i & 0xFF_FFFF),
            env: i & 63,
            krate: 7,
            len: 2,
            elems: [i, i.wrapping_mul(31), 0xFFFF_FFFF, 0xFFFF_FFFF],
        }
    }

    fn mk_entry(i: u32) -> SharedEntry {
        SharedEntry {
            ans: Answer {
                status: Status::Ok,
                cand: CandKind::Impl,
                why: Why::None,
                flags: (i & 0xFF) as u8,
                rec: i,
                args: i.wrapping_add(1),
                term: i.wrapping_add(2),
                binds: i.wrapping_add(3),
            },
            taint: i ^ 0xA5A5,
            args_inline: [i, i + 1, 0, 0],
            args_inline_len: 2,
            binds_inline: [i + 2, 0, 0, 0],
            binds_inline_len: 1,
        }
    }

    #[test]
    fn lock_free_shared_goal_cache_concurrent_stress_has_zero_tearing() {
        let cache = Arc::new(SharedGoalCache::new());
        assert_eq!(cache.len(), 0);
        assert!(cache.get(&mk_key(0)).is_none());

        let threads = 8usize;
        let n_keys = 4_096u32;
        std::thread::scope(|s| {
            for t in 0..threads {
                let c = Arc::clone(&cache);
                s.spawn(move || {
                    for round in 0..4u32 {
                        for k in 0..n_keys {
                            let idx = (k.wrapping_add((t as u32) * 517 + round * 131)) % n_keys;
                            let key = mk_key(idx);
                            let expect = mk_entry(idx);
                            if let Some(got) = c.get(&key) {
                                assert_eq!(got, expect, "torn or mismatched entry on key {idx}");
                            } else {
                                c.insert(key, expect);
                                if let Some(got) = c.get(&key) {
                                    assert_eq!(got, expect, "torn entry immediately after insert on key {idx}");
                                }
                            }
                        }
                    }
                });
            }
        });

        let mut hits = 0u32;
        for i in 0..n_keys {
            if let Some(got) = cache.get(&mk_key(i)) {
                assert_eq!(got, mk_entry(i));
                hits += 1;
            }
        }
        assert!(hits >= n_keys - 8, "expected nearly all {n_keys} keys cached, got {hits}");
        assert!(
            cache.len() >= hits as usize && cache.len() <= hits as usize + threads,
            "unexpected slot count {} for {} unique hits",
            cache.len(),
            hits
        );
    }
}
