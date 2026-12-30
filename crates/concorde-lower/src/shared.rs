//! What every lowering context of one build shares (`Cx::sh`): facts of the world that the shards would otherwise each
//! work out again, each computed once, by whichever shard first needs it, and read by all. Each is a function of the
//! world alone, so which shard computes it changes nothing.
//!
//! * Attribute bits per def (`attr_bits`): the attributes lowering asks about, found by one walk of the def's
//!   attributes in the expander's arena and one in the header AST, and whether instances of a fn take the hidden caller
//!   location (`Cx::track_caller`). Asked per call site, they were a walk of the def's attribute nodes in each shard
//!   (about 5% of lowering's CPU).
//! * Line tables per file (`lines`): the byte offset of every line start, for `Location`s (`Cx::line_col`), made with
//!   NEON (`newlines`) once per file per build rather than once per file per shard.
//! * File names as `Location`s print them (`names`), per file.
//! * The externally implementable items of the user crates (`eii`).
//! * Layouts of the types every shard has the same id for (`layouts`): the shards' common interner prefix, the
//!   checker's types and what the start added. Each such type is laid out once per build, not once per shard.
//! * Const values (`consts`): a const or static of that prefix evaluated by one shard is read by the others
//!   (`ceval_share.rs`).
//! * Resolved trait instances (`instances`): `(item, args)` whose inputs and resolved arguments lie in the shared
//!   prefix are resolved once per build instead of once per shard.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering};

/// Compact 16-bit per-def inline body classification (`Shared::body_meta`, `inline/mod.rs`).
pub mod bm {
    /// Exact non-syntax AST node count (`1..=224` when inlineable, `0` when ineligible).
    pub const NODES_MASK: u16 = 0x00FF;
    pub const HAS_LOOP: u16 = 1 << 8;
    pub const HAS_PANIC: u16 = 1 << 9;
    pub const TINY_TAIL: u16 = 1 << 10;
    pub const PURE_GETTER: u16 = 1 << 11;
    pub const COMBINATOR: u16 = 1 << 12;
    pub const POLY_PTR_LEAF: u16 = 1 << 13;
    pub const KNOWN: u16 = 1 << 14;
}

/// Non-overlapping bit pairs packed in `Shared::needs_drop: Box<[AtomicU16]>` and shard-local `Cx::nd: FxMap<u32, u16>`
/// (`ty.rs`, `ceval.rs`). Every query owns one disjoint `(KNOWN, VAL)` pair so caches never alias.
pub mod tf_bit {
    pub const DROP_KNOWN: u16 = 1 << 0;
    pub const DROP_VAL: u16 = 1 << 1;
    pub const COPY_KNOWN: u16 = 1 << 2;
    pub const COPY_VAL: u16 = 1 << 3;
    pub const FREEZE_KNOWN: u16 = 1 << 4;
    pub const FREEZE_VAL: u16 = 1 << 5;
    pub const UNEVAL_KNOWN: u16 = 1 << 6;
    pub const UNEVAL_VAL: u16 = 1 << 7;
    pub const UNPIN_KNOWN: u16 = 1 << 8;
    pub const UNPIN_VAL: u16 = 1 << 9;
    pub const UNSIZED_KNOWN: u16 = 1 << 10;
    pub const UNSIZED_VAL: u16 = 1 << 11;
}

/// Attribute bits (`Shared::attr_bits`).
pub mod ab {
    /// In the expander's arena (`Cx::has_attr`).
    pub const TRACK_CALLER: u32 = 1 << 0;
    pub const INHERIT_OVF: u32 = 1 << 1;
    pub const INTRINSIC: u32 = 1 << 2;
    pub const PROMOTABLE: u32 = 1 << 3;
    pub const PANIC_HANDLER: u32 = 1 << 4;
    /// Set alongside `LEAF_KNOWN` when the body is a `<= 10`-node single-tail, call/branch/arithmetic/index-free pure
    /// getter/wrapper eligible for zero-tax non-`#[inline]` inlining in Default & Size modes (`inline.rs`).
    pub const LEAF_PURE_GETTER: u32 = 1 << 5;
    /// Set alongside `LEAF_KNOWN` when the body is a `<= 40`-node loop-free combinator eligible for demand-only
    /// user/Cargo-crate explicit `#[inline]` elision in Default `-O0` (e.g. `Iter::next`, `Option::map`/`and_then`).
    pub const LEAF_COMBINATOR: u32 = 1 << 6;
    /// Set alongside `LEAF_KNOWN` when a call-free, predicate-free, non-exported, non-`#[track_caller]` pure-getter
    /// leaf is eligible for pre-lowering thin-pointer polymorphization (`*const T -> *const u8`, `&T -> &u8`, etc.).
    pub const POLY_PTR_LEAF: u32 = 1 << 7;
    /// Extra header attributes cached under `ab::HEADER` (`#[rustc_std_internal_symbol]`, `#[inline(never)]`).
    pub const H_STD_INTERNAL: u32 = 1 << 8;
    pub const H_INLINE_NEVER: u32 = 1 << 9;
    /// Set alongside `LEAF_KNOWN` when a Tier-1 body calls/names panic or backtrace helpers (`inline.rs`).
    pub const LEAF_HAS_PANIC: u32 = 1 << 10;
    /// Leaf-inlining size tier cached per def (`inline.rs`): 2-bit tier (`0` = ineligible, `1` = `<= 24`,
    /// `2` = `<= 64`, `3` = `> 64`) + `LEAF_KNOWN` (exact node counts + loop bit live in `Shared::body_meta`).
    pub const LEAF_TIER_SHIFT: u32 = 11;
    pub const LEAF_KNOWN: u32 = 1 << 13;
    /// Set alongside `LEAF_KNOWN` when the body is a single-tail, loop-free, return-free `<= 16`-node expression
    /// eligible for zero-compile-tax debug-mode `#[inline]` inlining (`inline.rs`).
    pub const LEAF_TINY_TAIL: u32 = 1 << 14;
    /// The arena's bits are set.
    pub const ARENA: u32 = 1 << 15;
    /// In the header AST (`Cx::item_attr`).
    pub const H_NOUNWIND: u32 = 1 << 16;
    pub const H_LEGACY_CONST: u32 = 1 << 17;
    pub const H_INTRINSIC: u32 = 1 << 18;
    pub const H_THREAD_LOCAL: u32 = 1 << 19;
    pub const H_NO_MANGLE: u32 = 1 << 20;
    pub const H_EXPORT_NAME: u32 = 1 << 21;
    pub const H_UNSAFE: u32 = 1 << 22;
    pub const H_GLOBAL_ALLOC: u32 = 1 << 23;
    pub const H_USED: u32 = 1 << 24;
    pub const H_LINK_NAME: u32 = 1 << 25;
    /// The header's bits are set.
    pub const HEADER: u32 = 1 << 26;
    /// `Cx::track_caller`'s answer (inherited from the trait's method, or an EII declaration's), once it is known.
    pub const TC: u32 = 1 << 27;
    pub const TC_KNOWN: u32 = 1 << 28;
    /// `#[inline]` / `#[inline(always)]` (excluding `#[inline(never)]`) and `#[cold]`.
    pub const H_INLINE: u32 = 1 << 29;
    pub const H_COLD: u32 = 1 << 30;
    pub const H_INLINE_ALWAYS: u32 = 1 << 31;

    /// The arena's bit of attribute `name`, if it is one of them.
    pub fn arena(name: &str) -> Option<u32> {
        Some(match name {
            "track_caller" => TRACK_CALLER,
            "rustc_inherit_overflow_checks" => INHERIT_OVF,
            "rustc_intrinsic" => INTRINSIC,
            "rustc_promotable" => PROMOTABLE,
            "panic_handler" => PANIC_HANDLER,
            _ => return None,
        })
    }

    /// The header's bit of attribute `name`, if it is one of them.
    pub fn header(name: &str) -> Option<u32> {
        Some(match name {
            "rustc_nounwind" => H_NOUNWIND,
            "rustc_legacy_const_generics" => H_LEGACY_CONST,
            "rustc_intrinsic" => H_INTRINSIC,
            "thread_local" => H_THREAD_LOCAL,
            "no_mangle" => H_NO_MANGLE,
            "export_name" => H_EXPORT_NAME,
            "unsafe" => H_UNSAFE,
            "global_allocator" => H_GLOBAL_ALLOC,
            "used" => H_USED,
            "link_name" => H_LINK_NAME,
            "inline" => H_INLINE,
            "inline_always" => H_INLINE_ALWAYS,
            "inline_never" => H_INLINE_NEVER,
            "rustc_std_internal_symbol" => H_STD_INTERNAL,
            "cold" => H_COLD,
            _ => return None,
        })
    }
}

pub struct Shared {
    /// Per def (`ab`); 0 until a shard asks.
    attrs: Box<[AtomicU32]>,
    /// Per def compact inline body classification (`bm`: exact node count `0..=224` + loop/panic/getter/tier flags).
    body_meta: Box<[AtomicU16]>,
    /// Per def pre-lowering `ShapeKey` polymorphization param mask (`bit 31` = known, `bits 0..31` = erasable generic
    /// param indices `0..31`; `0` until first queried).
    poly_mask: Box<[AtomicU32]>,
    /// Per trait method def: bit 0 = virtually called/reified (VFE), bit 1 = unhashable vtable built in `ceval.mode`.
    pub virt_called: Box<[AtomicU8]>,
    /// Partition-scoped `(trait_method_def, sig_hash)` entries for vtables built inside `ceval.mode`, so a single
    /// `const`/`static` `&dyn Fn()` vtable poisons ONLY its own `(meth, sig_hash)` partition instead of all `dyn Fn*`.
    pub ceval_vtable_sigs: std::sync::Mutex<concorde_cpu::FxSet<(u32, u64)>>,
    /// Per file of the corpus: its line starts, and its name in a `Location` (`Cx::file_name`).
    pub lines: Box<[OnceLock<Box<[u32]>>]>,
    pub names: Box<[OnceLock<Box<str>>]>,
    pub eii: OnceLock<crate::eii::Eii>,
    /// The layouts of the types of the shards' common interner prefix (`concorde_layout::LayoutTable`), made when the
    /// shards start.
    pub layouts: OnceLock<std::sync::Arc<concorde_layout::ty::LayoutTable>>,
    /// Per base type (`t < shared_below`): `0` = unknown, `1` = `fix_shapes` made no edits, `2` = needed fix.
    pub clean_shapes: OnceLock<Box<[AtomicU8]>>,
    /// Per base type (`t < shared_below`): bit-packed `AtomicU16` flags (`tf_bit`, `ty.rs`, `ceval.rs`):
    /// `needs_drop`, `is_copy`, `freeze`, `has_uneval`, `unpin_safe`, and `is_unsized` (`KNOWN` + `VAL` pairs).
    pub needs_drop: OnceLock<Box<[AtomicU16]>>,
    /// 64-stripe shared layout cache for shard-local monomorphized types (`t >= shared_below`) keyed by canonical form.
    pub canon_layouts: Stripes<concorde_layout::L>,
    /// 64-stripe shared coroutine layout shape cache keyed by canonical coroutine type form (`coro.rs`).
    pub coros: Stripes<std::sync::Arc<concorde_layout::calc_coro::CoroShape>>,
    /// That prefix (`Cx::shares`).
    pub prefix: OnceLock<crate::canon::Prefix>,
    /// Const values and failed evaluations, by `[kind, def, args..]` (`ceval_share.rs`).
    pub consts: Stripes<crate::ceval_share::Shared>,
    /// Lock-free 65,536-entry write-once 2-probe cache for 0/1-arg base trait resolutions (`Item` <= 2 args / `Virtual`).
    pub fast_instances: FastInstCache,
    /// True once any 0/1-arg base instance overflowed `fast_instances` (`>= 3` args, `Shim`, `Unresolved`) into `base_instances`.
    pub has_base_fallback: AtomicBool,
    /// Fallback 64-stripe cache for 0/1-arg base trait instances that don't fit `fast_instances`.
    pub base_instances: StripesU64<concorde_ty::solve_cpu::Instance>,
    /// Resolved multi-arg trait instances whose input and output arguments lie in the shared prefix, by `[item, args..]`.
    pub instances: Stripes<concorde_ty::solve_cpu::Instance>,
    /// Diagnostic origin chain for any instance queued with an unresolved `tk::INFER` type argument (`cx.rs`).
    /// Never locked on normal concrete builds.
    pub infer_origin: std::sync::Mutex<crate::FxMap<(u8, u32, u64), String>>,
    /// Dynamically verified `alloc::string::String` byte-buffer layout `(ptr_off, cap_off, len_off)` and
    /// `String::reserve(&mut self, usize)` def for zero-call direct `String` formatting (`fmt.rs`).
    pub string_fast_layout: OnceLock<Option<StringFastLayout>>,
    /// ADT defs implementing `core::ops::Drop` (`None` if any blanket/non-ADT `Drop` impl exists -> fallback to solver).
    pub drop_adts: OnceLock<Option<concorde_cpu::FxSet<u32>>>,
    /// ADT defs implementing `core::marker::Copy` (`None` if any blanket/non-ADT `Copy` impl exists -> fallback to solver).
    pub copy_adts: OnceLock<Option<concorde_cpu::FxSet<u32>>>,
    /// Cached def id of `core::mem::manually_drop::ManuallyDrop` (`u32::MAX` if absent).
    pub manually_drop_def: OnceLock<u32>,
    /// Cached def id of `core::marker::PhantomPinned` (`u32::MAX` if absent).
    pub phantom_pinned_def: OnceLock<u32>,
    /// Cached def id of `core::pin::unsafe_pinned::UnsafePinned` (`u32::MAX` if absent).
    pub unsafe_pinned_def: OnceLock<u32>,
}

/// Verified field layout of `alloc::string::String` (`Vec<u8>`) + `String::reserve` def for direct buffer formatting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StringFastLayout {
    pub ptr_off: u32,
    pub cap_off: u32,
    pub len_off: u32,
    pub reserve_def: u32,
}

/// A map from words to values, in stripes with a lock each (a key is asked for by one or a few shards, rarely at once).
pub struct Stripes<V> {
    stripes: Box<[Stripe<V>]>,
}

#[repr(align(128))]
struct Stripe<V>(std::sync::Mutex<crate::FxMap<Box<[u32]>, V>>);

const STRIPES: usize = 64;

impl<V: Clone> Stripes<V> {
    fn new() -> Stripes<V> {
        Stripes { stripes: (0..STRIPES).map(|_| Stripe(Default::default())).collect() }
    }

    fn stripe(&self, key: &[u32]) -> &std::sync::Mutex<crate::FxMap<Box<[u32]>, V>> {
        let h = key.iter().fold(0u32, |h, &w| h.rotate_left(5) ^ w).wrapping_mul(0x9E37_79B9);
        &self.stripes[(h >> 26) as usize % STRIPES].0
    }

    pub fn get(&self, key: &[u32]) -> Option<V> {
        self.stripe(key).lock().unwrap_or_else(|e| e.into_inner()).get(key).cloned()
    }

    /// Puts `v` under `key` unless a value is there already (every shard's is the same).
    pub fn put(&self, key: &[u32], v: V) {
        let mut g = self.stripe(key).lock().unwrap_or_else(|e| e.into_inner());
        if !g.contains_key(key) {
            g.insert(key.into(), v);
        }
    }
}

const INST_CACHE_BITS: usize = 16;
const INST_CACHE_LEN: usize = 1 << INST_CACHE_BITS;
const INST_CACHE_MASK: usize = INST_CACHE_LEN - 1;

#[repr(align(32))]
#[derive(Default)]
struct FastInstSlot {
    /// Monotonic write-once state: `0` = empty, `1` = writing (claimed via CAS), `2` = published forever.
    seq: AtomicU64,
    key: AtomicU64,
    val0: AtomicU64,
    val1: AtomicU64,
}

/// Lock-free 65,536-entry immutable write-once 2-probe cache for 0/1-arg base trait resolutions.
pub struct FastInstCache {
    slots: Box<[FastInstSlot]>,
}

impl FastInstCache {
    fn new() -> Self {
        Self { slots: (0..INST_CACHE_LEN).map(|_| FastInstSlot::default()).collect() }
    }

    #[inline]
    fn idx(key: u64) -> usize {
        ((key.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> (64 - INST_CACHE_BITS)) as usize & INST_CACHE_MASK
    }

    #[inline]
    fn decode(v0: u64, v1: u64) -> Option<concorde_ty::solve_cpu::Instance> {
        let tag = (v0 >> 32) as u32;
        let def = v0 as u32;
        match tag {
            1 => Some(concorde_ty::solve_cpu::Instance::Item { def, args: Vec::new() }),
            2 => Some(concorde_ty::solve_cpu::Instance::Item { def, args: vec![v1 as u32] }),
            3 => Some(concorde_ty::solve_cpu::Instance::Item { def, args: vec![v1 as u32, (v1 >> 32) as u32] }),
            4 => Some(concorde_ty::solve_cpu::Instance::Virtual { method: def, slot: v1 as u32 }),
            _ => None,
        }
    }

    #[inline]
    pub fn get(&self, key: u64) -> Option<concorde_ty::solve_cpu::Instance> {
        let i0 = Self::idx(key);
        let i1 = (i0 + 1) & INST_CACHE_MASK;
        for idx in [i0, i1] {
            let slot = &self.slots[idx];
            let state = slot.seq.load(Ordering::Acquire);
            if state == 0 {
                // `seq` transitions strictly monotonically `0 -> 1 -> 2` and `put(key)` always tries `i0` first,
                // so `key` can never have been placed in `i1` while `i0` is still `0`.
                return None;
            }
            if state == 2 && slot.key.load(Ordering::Relaxed) == key {
                return Self::decode(slot.val0.load(Ordering::Relaxed), slot.val1.load(Ordering::Relaxed));
            }
        }
        None
    }

    /// Attempts to publish `inst` under `key` into one of its 2 probe slots; returns `false` if `inst`'s shape does
    /// not fit or both probe slots are already claimed by other keys (caller falls back to `StripesU64`).
    #[inline]
    pub fn put(&self, key: u64, inst: &concorde_ty::solve_cpu::Instance) -> bool {
        let (v0, v1) = match inst {
            concorde_ty::solve_cpu::Instance::Item { def, args } if args.len() <= 2 => {
                let tag = (1 + args.len()) as u64;
                let a0 = args.first().copied().unwrap_or(0) as u64;
                let a1 = args.get(1).copied().unwrap_or(0) as u64;
                ((tag << 32) | (*def as u64), (a1 << 32) | a0)
            }
            concorde_ty::solve_cpu::Instance::Virtual { method, slot } => {
                ((4u64 << 32) | (*method as u64), *slot as u64)
            }
            _ => return false,
        };
        let i0 = Self::idx(key);
        let i1 = (i0 + 1) & INST_CACHE_MASK;
        for idx in [i0, i1] {
            let slot = &self.slots[idx];
            let state = slot.seq.load(Ordering::Acquire);
            if state == 2 {
                if slot.key.load(Ordering::Relaxed) == key {
                    return true;
                }
                continue;
            }
            if state == 1 {
                continue;
            }
            match slot.seq.compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => {
                    slot.key.store(key, Ordering::Relaxed);
                    slot.val0.store(v0, Ordering::Relaxed);
                    slot.val1.store(v1, Ordering::Relaxed);
                    slot.seq.store(2, Ordering::Release);
                    return true;
                }
                Err(2) => {
                    if slot.key.load(Ordering::Relaxed) == key {
                        return true;
                    }
                }
                Err(_) => {}
            }
        }
        false
    }
}

/// A map from `u64` keys to values in 64 cache-line-aligned stripes (zero heap key allocation).
pub struct StripesU64<V> {
    stripes: Box<[StripeU64<V>]>,
}

#[repr(align(128))]
struct StripeU64<V>(std::sync::Mutex<crate::FxMap<u64, V>>);

impl<V: Clone> StripesU64<V> {
    fn new() -> StripesU64<V> {
        StripesU64 { stripes: (0..STRIPES).map(|_| StripeU64(Default::default())).collect() }
    }

    #[inline]
    fn stripe(&self, key: u64) -> &std::sync::Mutex<crate::FxMap<u64, V>> {
        let h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        &self.stripes[(h >> 58) as usize].0
    }

    pub fn get(&self, key: u64) -> Option<V> {
        self.stripe(key).lock().unwrap_or_else(|e| e.into_inner()).get(&key).cloned()
    }

    pub fn put(&self, key: u64, v: V) {
        self.stripe(key).lock().unwrap_or_else(|e| e.into_inner()).entry(key).or_insert(v);
    }
}

impl crate::cx::Cx<'_> {
    /// The shards' common interner prefix, when this context shares the build's tables of it (a lowering shard).
    pub fn shares(&self) -> Option<crate::canon::Prefix> {
        if self.lc.tcx.shared_below == 0 {
            return None;
        }
        self.sh.prefix.get().copied()
    }

    /// Resolves `item<args>` (with `env = 0`), caching 0-arg and 1-arg resolutions lock-free per shard (`inst_cache_1`)
    /// backed by zero-alloc `u64` `Shared::base_instances`, and sharing multi-arg base resolutions via `Shared::instances`.
    pub fn resolve_instance(&mut self, item: u32, args: &[u32]) -> concorde_ty::solve_cpu::Instance {
        use concorde_resolve::consts::dk;
        use concorde_ty::consts::UNSET;
        use concorde_ty::solve_cpu::Instance;
        let parent = self.w.parent(item);
        if parent == UNSET || self.w.kind(parent) != dk::TRAIT {
            return Instance::Item { def: item, args: args.to_vec() };
        }
        let inst_shareable = |p: crate::canon::Prefix, inst: &Instance| match inst {
            Instance::Item { args, .. } | Instance::Shim { args, .. } => crate::ceval_share::old_args(p, args),
            Instance::Virtual { .. } | Instance::Unresolved(..) => true,
        };
        if args.len() <= 1 {
            let arg0 = args.first().copied().unwrap_or(u32::MAX);
            let k = ((item as u64) << 32) | (arg0 as u64);
            if let Some(inst) = self.inst_cache_1.get(&k) {
                return inst.clone();
            }
            let shared_p = self.shares().filter(|&p| crate::ceval_share::old_args(p, args));
            if shared_p.is_some()
                && let Some(inst) = self.sh.fast_instances.get(k).or_else(|| {
                    self.sh.has_base_fallback.load(Ordering::Acquire).then(|| self.sh.base_instances.get(k)).flatten()
                })
            {
                self.inst_cache_1.insert(k, inst.clone());
                return inst;
            }
            let inst = self.resolve_instance_uncached(item, args);
            if let Some(p) = shared_p
                && inst_shareable(p, &inst)
                && !self.sh.fast_instances.put(k, &inst)
            {
                self.sh.base_instances.put(k, inst.clone());
                if !self.sh.has_base_fallback.load(Ordering::Relaxed) {
                    self.sh.has_base_fallback.store(true, Ordering::Release);
                }
            }
            self.inst_cache_1.insert(k, inst.clone());
            return inst;
        }
        if args.len() == 2 {
            let k = (item, args[0], args[1]);
            if let Some(inst) = self.inst_cache_2.get(&k) {
                return inst.clone();
            }
            let shared_p = self.shares().filter(|&p| crate::ceval_share::old_args(p, args));
            let key = [item, args[0], args[1]];
            if shared_p.is_some()
                && let Some(inst) = self.sh.instances.get(&key)
            {
                self.inst_cache_2.insert(k, inst.clone());
                return inst;
            }
            let inst = self.resolve_instance_uncached(item, args);
            if let Some(p) = shared_p
                && inst_shareable(p, &inst)
            {
                self.sh.instances.put(&key, inst.clone());
            }
            self.inst_cache_2.insert(k, inst.clone());
            return inst;
        }
        let mut stack = [0u32; 9];
        let heap;
        let key: &[u32] = if args.len() < stack.len() {
            stack[0] = item;
            stack[1..1 + args.len()].copy_from_slice(args);
            &stack[..1 + args.len()]
        } else {
            let mut v = Vec::with_capacity(1 + args.len());
            v.push(item);
            v.extend_from_slice(args);
            heap = v;
            &heap
        };
        if let Some(inst) = self.inst_cache_n.get(key) {
            return inst.clone();
        }
        let shared_p = self.shares().filter(|&p| crate::ceval_share::old_args(p, args));
        if shared_p.is_some()
            && let Some(inst) = self.sh.instances.get(key)
        {
            self.inst_cache_n.insert(key.into(), inst.clone());
            return inst;
        }
        let inst = self.resolve_instance_uncached(item, args);
        if let Some(p) = shared_p
            && inst_shareable(p, &inst)
        {
            self.sh.instances.put(key, inst.clone());
        }
        self.inst_cache_n.insert(key.into(), inst.clone());
        inst
    }
}

impl Shared {
    pub fn new(n_defs: usize, n_files: usize) -> Shared {
        Shared {
            attrs: (0..n_defs).map(|_| AtomicU32::new(0)).collect(),
            body_meta: (0..n_defs).map(|_| AtomicU16::new(0)).collect(),
            poly_mask: (0..n_defs).map(|_| AtomicU32::new(0)).collect(),
            virt_called: (0..n_defs).map(|_| AtomicU8::new(0)).collect(),
            ceval_vtable_sigs: Default::default(),
            lines: (0..n_files).map(|_| OnceLock::new()).collect(),
            names: (0..n_files).map(|_| OnceLock::new()).collect(),
            eii: OnceLock::new(),
            layouts: OnceLock::new(),
            clean_shapes: OnceLock::new(),
            needs_drop: OnceLock::new(),
            canon_layouts: Stripes::new(),
            coros: Stripes::new(),
            prefix: OnceLock::new(),
            consts: Stripes::new(),
            fast_instances: FastInstCache::new(),
            has_base_fallback: AtomicBool::new(false),
            base_instances: StripesU64::new(),
            instances: Stripes::new(),
            infer_origin: Default::default(),
            string_fast_layout: OnceLock::new(),
            drop_adts: OnceLock::new(),
            copy_adts: OnceLock::new(),
            manually_drop_def: OnceLock::new(),
            phantom_pinned_def: OnceLock::new(),
            unsafe_pinned_def: OnceLock::new(),
        }
    }

    /// Shared empty dummy instance used as a zero-allocation replacement when offloading `Arc<Shared>` drops off the
    /// critical path (`Cx::take_garbage`).
    pub(crate) fn empty_arc() -> std::sync::Arc<Shared> {
        static EMPTY: OnceLock<std::sync::Arc<Shared>> = OnceLock::new();
        EMPTY
            .get_or_init(|| {
                std::sync::Arc::new(Shared {
                    attrs: Box::default(),
                    body_meta: Box::default(),
                    poly_mask: Box::default(),
                    virt_called: Box::default(),
                    ceval_vtable_sigs: Default::default(),
                    lines: Box::default(),
                    names: Box::default(),
                    eii: OnceLock::new(),
                    layouts: OnceLock::new(),
                    clean_shapes: OnceLock::new(),
                    needs_drop: OnceLock::new(),
                    canon_layouts: Stripes { stripes: Box::default() },
                    coros: Stripes { stripes: Box::default() },
                    prefix: OnceLock::new(),
                    consts: Stripes { stripes: Box::default() },
                    fast_instances: FastInstCache { slots: Box::default() },
                    has_base_fallback: AtomicBool::new(false),
                    base_instances: StripesU64 { stripes: Box::default() },
                    instances: Stripes { stripes: Box::default() },
                    infer_origin: Default::default(),
                    string_fast_layout: OnceLock::new(),
                    drop_adts: OnceLock::new(),
                    copy_adts: OnceLock::new(),
                    manually_drop_def: OnceLock::new(),
                    phantom_pinned_def: OnceLock::new(),
                    unsafe_pinned_def: OnceLock::new(),
                })
            })
            .clone()
    }

    /// Lock-free read of def `d`'s cached bits when group `done` is already populated (`None` if not yet computed).
    #[inline]
    pub fn attr_bits_if_known(&self, d: u32, done: u32) -> Option<u32> {
        let v = self.attrs.get(d as usize)?.load(Ordering::Acquire);
        (v & done != 0).then_some(v)
    }

    /// The bits of def `d` that `done` says are set, made with `make` (all of that group's bits, and `done`) when they
    /// are not. `None` for a def past the table.
    pub fn attr_bits(&self, d: u32, done: u32, make: impl FnOnce() -> u32) -> Option<u32> {
        let a = self.attrs.get(d as usize)?;
        let v = a.load(Ordering::Acquire);
        if v & done != 0 {
            return Some(v);
        }
        let made = make() | done;
        Some(a.fetch_or(made, Ordering::AcqRel) | made)
    }

    /// Records bits of def `d` (`attr_bits`' groups, or `ab::TC_KNOWN` with `ab::TC`).
    pub fn set_bits(&self, d: u32, bits: u32) {
        if let Some(a) = self.attrs.get(d as usize) {
            a.fetch_or(bits, Ordering::AcqRel);
        }
    }

    /// Lock-free read of def `d`'s compact inline body metadata (`bm::*`), or `0` if not yet classified.
    #[inline]
    pub fn inline_body_meta(&self, d: u32) -> u16 {
        self.body_meta.get(d as usize).map_or(0, |a| a.load(Ordering::Acquire))
    }

    /// Publishes def `d`'s compact inline body metadata (`bm::*`, always sets `bm::KNOWN`).
    #[inline]
    pub fn set_inline_body_meta(&self, d: u32, meta: u16) {
        if let Some(a) = self.body_meta.get(d as usize) {
            a.store(meta | bm::KNOWN, Ordering::Release);
        }
    }

    /// Snapshots all per-def attribute bits (`Shared::attrs`) for `PriorPack` persistence.
    pub fn snapshot_attr_bits(&self) -> Vec<u32> {
        self.attrs.iter().map(|a| a.load(Ordering::Relaxed)).collect()
    }

    /// Pre-seeds `Shared::attrs` from a deserialized `Prior::attr_bits` snapshot (for zero-GPU pack-only lowering).
    pub fn seed_attr_bits(&self, bits: &[u32]) {
        for (a, &v) in self.attrs.iter().zip(bits.iter()) {
            if v != 0 {
                a.store(v, Ordering::Relaxed);
            }
        }
    }

    /// Cached per-def pre-lowering `ShapeKey` erasable generic parameter bitmask (`bits 0..31`), computed once per def.
    #[inline]
    pub fn poly_mask(&self, d: u32, make: impl FnOnce() -> u32) -> u32 {
        const KNOWN: u32 = 1 << 31;
        let Some(a) = self.poly_mask.get(d as usize) else {
            return 0;
        };
        let v = a.load(Ordering::Acquire);
        if v & KNOWN != 0 {
            return v & !KNOWN;
        }
        let m = make() & !KNOWN;
        a.store(m | KNOWN, Ordering::Release);
        m
    }

    /// The bits of def `d` as they are.
    pub fn bits(&self, d: u32) -> u32 {
        self.attrs.get(d as usize).map_or(0, |a| a.load(Ordering::Acquire))
    }

    /// Marks trait method `method` as virtually called/reified in the closed program (bit 0; guarded read-before-write
    /// to avoid cross-core cache-line bouncing across lowering shards).
    #[inline]
    pub fn mark_virt_called(&self, method: u32) {
        if let Some(a) = self.virt_called.get(method as usize)
            && (a.load(Ordering::Relaxed) & 1) == 0
        {
            a.fetch_or(1, Ordering::Relaxed);
        }
    }

    /// Marks trait method `method` as having a vtable built inside `ceval.mode` (bit 1), which copies vtable bytes
    /// without recording `vtable_method_relocs`; blocks whole-program devirtualization for `method`.
    #[inline]
    pub fn mark_vtable_ceval(&self, method: u32) {
        if let Some(a) = self.virt_called.get(method as usize)
            && (a.load(Ordering::Relaxed) & 2) == 0
        {
            a.fetch_or(2, Ordering::Relaxed);
        }
    }

    /// Marks a specific `(method, sig_hash)` partition as having a vtable built inside `ceval.mode`, blocking
    /// devirtualization ONLY for that partition (instead of whole-method poisoning).
    #[inline]
    pub fn mark_vtable_ceval_sig(&self, method: u32, sig_hash: u64) {
        self.ceval_vtable_sigs.lock().unwrap_or_else(|e| e.into_inner()).insert((method, sig_hash));
    }

    /// Snapshots partition-scoped `ceval` vtable poisons for `devirt_single_impl_vtable_calls`.
    pub fn snapshot_ceval_vtable_sigs(&self) -> concorde_cpu::FxSet<(u32, u64)> {
        self.ceval_vtable_sigs.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Whether any vtable for `method` was constructed inside `ceval.mode` with an unhashable signature.
    #[inline]
    pub fn vtable_in_ceval(&self, method: u32) -> bool {
        self.virt_called.get(method as usize).is_some_and(|a| (a.load(Ordering::Relaxed) & 2) != 0)
    }

    /// Materializes the closed-world `virt_called` table for `concorde_codegen::strip::Funcs::reachable` (VFE).
    pub fn snapshot_virt_called(&self) -> Vec<bool> {
        self.virt_called.iter().map(|a| (a.load(Ordering::Relaxed) & 1) != 0).collect()
    }
}

/// Pushes `at + i` for every newline `s[i]`: one 64-bit mask per 64 bytes from NEON compares when NEON is enabled,
/// falling back cleanly to the scalar loop otherwise.
pub fn newlines(s: &[u8], at: u32, out: &mut Vec<u32>) {
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    if concorde_cpu::Capabilities::global().has_neon() {
        // SAFETY: every load reads 16 bytes inside `s[i..i + 64]`, which `i + 64 <= s.len()` keeps in bounds.
        unsafe {
            use std::arch::aarch64::*;
            let nl = vdupq_n_u8(b'\n');
            let bitw = vld1q_u8([1u8, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128].as_ptr());
            while i + 64 <= s.len() {
                let p = s.as_ptr().add(i);
                let m0 = vandq_u8(vceqq_u8(vld1q_u8(p), nl), bitw);
                let m1 = vandq_u8(vceqq_u8(vld1q_u8(p.add(16)), nl), bitw);
                let m2 = vandq_u8(vceqq_u8(vld1q_u8(p.add(32)), nl), bitw);
                let m3 = vandq_u8(vceqq_u8(vld1q_u8(p.add(48)), nl), bitw);
                let s4 = vpaddq_u8(vpaddq_u8(m0, m1), vpaddq_u8(m2, m3));
                let mut mask = vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(s4, s4)));
                let base = at + i as u32;
                while mask != 0 {
                    out.push(base + mask.trailing_zeros());
                    mask &= mask - 1;
                }
                i += 64;
            }
        }
    }
    for (k, &b) in s[i..].iter().enumerate() {
        if b == b'\n' {
            out.push(at + (i + k) as u32);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn newlines_equal_a_byte_scan() {
        // Every byte value around newlines, every alignment of the input and of its tail, blocks with many newlines.
        let mut s: Vec<u8> = (0..=255u8).collect();
        s.extend(b"\n\n\x0a\x8a\x0b\x09\n");
        s.extend([b'\n'; 130]);
        for k in 0..300 {
            s.push(if k % 7 == 0 { b'\n' } else { (k * 37 % 251) as u8 });
        }
        for lo in 0..70 {
            for hi in s.len() - 70..=s.len() {
                let t = &s[lo..hi];
                let mut fast = vec![];
                super::newlines(t, 5, &mut fast);
                let slow: Vec<u32> =
                    t.iter().enumerate().filter(|(_, b)| **b == b'\n').map(|(i, _)| 5 + i as u32).collect();
                assert_eq!(fast, slow, "lo {lo} hi {hi}");
            }
        }
    }

    #[test]
    fn fast_inst_cache_roundtrips_items_and_virtuals_lock_free() {
        use concorde_ty::solve_cpu::Instance;
        let c = super::FastInstCache::new();
        let i0 = Instance::Item { def: 11, args: vec![] };
        let i1 = Instance::Item { def: 22, args: vec![101] };
        let i2 = Instance::Item { def: 33, args: vec![201, 202] };
        let i3 = Instance::Item { def: 44, args: vec![1, 2, 3] };
        let v = Instance::Virtual { method: 55, slot: 4 };
        assert!(c.put(1, &i0));
        assert!(c.put(2, &i1));
        assert!(c.put(3, &i2));
        assert!(!c.put(4, &i3), "3-arg Item must fall back to StripesU64");
        assert!(c.put(5, &v));
        assert_eq!(c.get(1), Some(i0));
        assert_eq!(c.get(2), Some(i1));
        assert_eq!(c.get(3), Some(i2));
        assert_eq!(c.get(4), None);
        assert_eq!(c.get(5), Some(v));
    }

    #[test]
    fn fast_inst_cache_concurrent_collisions_never_tear() {
        use concorde_ty::solve_cpu::Instance;
        use std::sync::{Arc, Barrier};

        // Construct 6 distinct keys that all collide on the exact same primary bucket `idx(k) == target_idx`,
        // forcing 2-probe occupancy + StripesU64 fallback under 8-thread concurrent read/write pressure.
        let target_idx = super::FastInstCache::idx(42);
        let mut keys = Vec::new();
        let mut cand = 1u64;
        while keys.len() < 6 {
            if super::FastInstCache::idx(cand) == target_idx {
                keys.push(cand);
            }
            cand += 1;
        }
        let expected: Vec<(u64, Instance)> = keys
            .iter()
            .enumerate()
            .map(|(i, &k)| {
                let inst = match i % 4 {
                    0 => Instance::Item { def: 1000 + i as u32, args: vec![] },
                    1 => Instance::Item { def: 2000 + i as u32, args: vec![10 + i as u32] },
                    2 => Instance::Item { def: 3000 + i as u32, args: vec![20 + i as u32, 30 + i as u32] },
                    _ => Instance::Virtual { method: 4000 + i as u32, slot: i as u32 },
                };
                (k, inst)
            })
            .collect();

        for _round in 0..32 {
            let cache = Arc::new(super::FastInstCache::new());
            let fallback = Arc::new(super::StripesU64::new());
            let barrier = Arc::new(Barrier::new(8));
            let expected = Arc::new(expected.clone());
            std::thread::scope(|s| {
                for tid in 0..8usize {
                    let cache = Arc::clone(&cache);
                    let fallback = Arc::clone(&fallback);
                    let barrier = Arc::clone(&barrier);
                    let expected = Arc::clone(&expected);
                    s.spawn(move || {
                        barrier.wait();
                        for iter in 0..2000usize {
                            let (k, ref want) = expected[(tid + iter) % expected.len()];
                            if let Some(got) = cache.get(k) {
                                assert_eq!(&got, want, "torn read detected on key {k}");
                            } else if !cache.put(k, want) {
                                fallback.put(k, want.clone());
                            }
                            if let Some(got) = cache.get(k) {
                                assert_eq!(&got, want, "torn read after put on key {k}");
                            } else if let Some(got) = fallback.get(k) {
                                assert_eq!(&got, want, "fallback mismatch on key {k}");
                            }
                        }
                    });
                }
            });
            for (k, want) in expected.iter() {
                let got = cache.get(*k).or_else(|| fallback.get(*k));
                assert_eq!(got.as_ref(), Some(want), "key {k} must be retrievable from cache or fallback");
            }
        }
    }

    #[test]
    fn tf_bit_masks_are_strictly_disjoint_and_never_collide() {
        use super::tf_bit::*;
        use std::sync::atomic::{AtomicU16, Ordering};

        let all = [
            DROP_KNOWN,
            DROP_VAL,
            COPY_KNOWN,
            COPY_VAL,
            FREEZE_KNOWN,
            FREEZE_VAL,
            UNEVAL_KNOWN,
            UNEVAL_VAL,
            UNPIN_KNOWN,
            UNPIN_VAL,
            UNSIZED_KNOWN,
            UNSIZED_VAL,
        ];
        let mut seen = 0u16;
        for bit in all {
            assert_eq!(bit.count_ones(), 1, "tf_bit mask {bit:#x} must be a single bit");
            assert_eq!(seen & bit, 0, "tf_bit mask {bit:#x} collides with an existing bit");
            seen |= bit;
        }
        // Regression lock: setting `unpin_safe = true` must never alias `has_uneval`, and vice versa.
        let slot = AtomicU16::new(0);
        slot.fetch_or(UNPIN_KNOWN | UNPIN_VAL, Ordering::Relaxed);
        let v = slot.load(Ordering::Relaxed);
        assert_eq!(v & UNEVAL_KNOWN, 0);
        assert_eq!(v & UNSIZED_KNOWN, 0);
        slot.fetch_or(UNEVAL_KNOWN, Ordering::Relaxed);
        let v2 = slot.load(Ordering::Relaxed);
        assert_eq!(v2 & (UNPIN_KNOWN | UNPIN_VAL), UNPIN_KNOWN | UNPIN_VAL);
        assert_eq!(v2 & (UNEVAL_KNOWN | UNEVAL_VAL), UNEVAL_KNOWN);
    }
}
