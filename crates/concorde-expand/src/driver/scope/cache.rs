//! Epoch-versioned sharded resolution cache, per-worker direct-mapped memo, and stack-backed `SmallBuf`.

use crate::arena::NONE;

const CACHE_SHARDS: usize = 128;
const MEMO_BARE_SLOTS: usize = 128;
const MEMO_QUAL_SLOTS: usize = 64;

/// Stack-backed small vector (zero heap allocations up to `N` elements).
pub(super) struct SmallBuf<T: Copy + Default, const N: usize> {
    stack: [T; N],
    len: usize,
    heap: Option<Vec<T>>,
}

impl<T: Copy + Default, const N: usize> Default for SmallBuf<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy + Default, const N: usize> std::ops::Deref for SmallBuf<T, N> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        self.heap.as_deref().unwrap_or(&self.stack[..self.len])
    }
}

impl<T: Copy + Default, const N: usize> FromIterator<T> for SmallBuf<T, N> {
    fn from_iter<I: IntoIterator<Item = T>>(items: I) -> Self {
        let mut b = Self::new();
        items.into_iter().for_each(|v| b.push(v));
        b
    }
}

impl<T: Copy + Default, const N: usize> SmallBuf<T, N> {
    #[inline]
    pub(super) fn new() -> Self {
        SmallBuf { stack: [T::default(); N], len: 0, heap: None }
    }

    #[inline]
    pub(super) fn push(&mut self, v: T) {
        if let Some(h) = self.heap.as_mut() {
            h.push(v);
        } else if self.len < N {
            self.stack[self.len] = v;
            self.len += 1;
        } else {
            let mut h = Vec::with_capacity(N * 2);
            h.extend_from_slice(&self.stack);
            h.push(v);
            self.heap = Some(h);
        }
    }

    #[inline]
    pub(super) fn pop(&mut self) -> Option<T> {
        if let Some(h) = self.heap.as_mut() {
            h.pop()
        } else if self.len > 0 {
            self.len -= 1;
            Some(self.stack[self.len])
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn extend_from_slice(&mut self, s: &[T]) {
        for &v in s {
            self.push(v);
        }
    }

    #[inline]
    pub(super) fn as_mut_slice(&mut self) -> &mut [T] {
        self.heap.as_deref_mut().unwrap_or(&mut self.stack[..self.len])
    }
}

#[inline]
fn segs_to_arr4(segs: &[(u32, u32)]) -> [u32; 4] {
    let mut arr = [0u32; 4];
    for (i, &(s, _)) in segs.iter().enumerate() {
        arr[i] = s;
    }
    arr
}

/// Stack-allocated segment key for qualified path resolution cache (0 heap allocs for paths up to 4 segments).
#[derive(Clone, PartialEq, Eq, Hash)]
enum SegsKey {
    Inline(u8, [u32; 4]),
    Heap(Box<[u32]>),
}

impl SegsKey {
    fn from_segs(segs: &[(u32, u32)]) -> Self {
        if segs.len() <= 4 {
            SegsKey::Inline(segs.len() as u8, segs_to_arr4(segs))
        } else {
            SegsKey::Heap(segs.iter().map(|&(s, _)| s).collect())
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) struct QualKey {
    own: u16,
    mod_node: u32,
    inner_block: u32,
    global: bool,
    dollar: Option<u16>,
    segs: SegsKey,
}

impl QualKey {
    pub(super) fn new(
        own: u16,
        mod_node: u32,
        inner_block: u32,
        global: bool,
        dollar: Option<u16>,
        segs: &[(u32, u32)],
    ) -> Self {
        // Cross-crate `$crate::...` paths depend only on the `$crate` crate and path segments, never on the calling
        // crate or module, so every call site across all crates shares one cache entry.
        let (k_own, k_mod, k_blk) =
            if dollar.is_some_and(|c| c != own) { (u16::MAX, NONE, NONE) } else { (own, mod_node, inner_block) };
        QualKey { own: k_own, mod_node: k_mod, inner_block: k_blk, global, dollar, segs: SegsKey::from_segs(segs) }
    }

    pub(super) fn shard(&self) -> usize {
        let last = match &self.segs {
            SegsKey::Inline(n, a) => a[(*n as usize).saturating_sub(1)],
            SegsKey::Heap(v) => v.last().copied().unwrap_or(0),
        };
        shard_hash(self.own, self.mod_node, last)
    }
}

#[inline]
pub(super) fn shard_hash(own: u16, mod_node: u32, sym: u32) -> usize {
    let mut x = (own as u64)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add((mod_node as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
        .wrapping_add((sym as u64).wrapping_mul(0x94d0_49bb_1331_11eb));
    x ^= x >> 32;
    (x as usize) & (CACHE_SHARDS - 1)
}

#[derive(Default)]
pub(super) struct CacheShard {
    epoch: (usize, u64),
    pub(super) bare: concorde_cpu::FxMap<(u16, u32, u32, u32), Option<u32>>,
    pub(super) imported: concorde_cpu::FxMap<(u16, u32, u32, u32), Option<u32>>,
    pub(super) qual: concorde_cpu::FxMap<QualKey, Option<u32>>,
    /// Exported-macro DFS lookup cache keyed only on `exports.len()` (unaffected by `use` renames).
    exports_len: usize,
    pub(super) exported: concorde_cpu::FxMap<(u16, u32, u8), Option<u32>>,
}

impl CacheShard {
    fn reset(&mut self, epoch: (usize, u64)) {
        self.epoch = epoch;
        self.bare.clear();
        self.imported.clear();
        self.qual.clear();
    }
}

/// 128-byte aligned shard wrapper preventing cache-line false sharing across Apple Silicon P-cores.
#[repr(align(128))]
struct AlignedShard(std::sync::RwLock<CacheShard>);

/// Thread-safe, epoch-versioned sharded memoization cache for macro name resolution.
pub(crate) struct ResolveCache {
    shards: Box<[AlignedShard; CACHE_SHARDS]>,
}

impl Default for ResolveCache {
    fn default() -> Self {
        ResolveCache {
            shards: Box::new(std::array::from_fn(|_| AlignedShard(std::sync::RwLock::new(CacheShard::default())))),
        }
    }
}

impl ResolveCache {
    pub(super) fn get<T>(&self, shard: usize, epoch: (usize, u64), f: impl FnOnce(&CacheShard) -> Option<T>) -> Option<T> {
        let s = self.shards[shard].0.read().unwrap_or_else(|e| e.into_inner());
        (s.epoch == epoch).then(|| f(&s)).flatten()
    }

    pub(super) fn put(&self, shard: usize, epoch: (usize, u64), f: impl FnOnce(&mut CacheShard)) {
        let mut s = self.shards[shard].0.write().unwrap_or_else(|e| e.into_inner());
        if s.epoch != epoch {
            s.reset(epoch);
        }
        f(&mut s);
    }

    pub(super) fn get_exported(&self, shard: usize, exports_len: usize, key: (u16, u32, u8)) -> Option<Option<u32>> {
        let s = self.shards[shard].0.read().unwrap_or_else(|e| e.into_inner());
        (s.exports_len == exports_len).then(|| s.exported.get(&key).copied()).flatten()
    }

    pub(super) fn put_exported(&self, shard: usize, exports_len: usize, key: (u16, u32, u8), val: Option<u32>) {
        let mut s = self.shards[shard].0.write().unwrap_or_else(|e| e.into_inner());
        if s.exports_len != exports_len {
            s.exports_len = exports_len;
            s.exported.clear();
        }
        s.exported.insert(key, val);
    }
}

#[derive(Clone, Copy, Default)]
struct BareSlot {
    /// `0` = empty, `1` = bare `resolve_path`, `2` = `resolve_imported`.
    tag: u8,
    own: u16,
    mod_node: u32,
    inner_block: u32,
    sym: u32,
    /// `NONE` encodes `None`; otherwise `Some(val)`.
    val: u32,
}

#[derive(Clone, Copy, Default)]
struct QualSlot {
    /// `0` = empty; `2..=4` = segment count.
    len: u8,
    global: bool,
    own: u16,
    /// `u16::MAX` encodes `None`; otherwise `Some(dollar)`.
    dollar: u16,
    mod_node: u32,
    inner_block: u32,
    segs: [u32; 4],
    /// `NONE` encodes `None`; otherwise `Some(val)`.
    val: u32,
}

/// Per-worker memo of the most recent enclosing `MOD | FILE | use-bearing E_BLOCK` ancestor's resolution context and
/// a small lock-free direct-mapped bare/qualified cache during a read-only parallel resolution batch (`prescan_uses` /
/// `with_renames_read` has already ensured `renames` is caught up).
#[derive(Clone, Copy)]
pub(crate) struct ResolveCtxMemo<'a> {
    pub(super) renames: Option<&'a super::Renames>,
    pub(super) anchor: u32,
    pub(super) ctx: ((usize, u64), u16, u32, u32),
    cache_epoch: Option<(usize, u64)>,
    bare: [BareSlot; MEMO_BARE_SLOTS],
    qual: [QualSlot; MEMO_QUAL_SLOTS],
}

impl Default for ResolveCtxMemo<'_> {
    fn default() -> Self {
        ResolveCtxMemo {
            renames: None,
            anchor: NONE,
            ctx: ((0, 0), 0, NONE, NONE),
            cache_epoch: None,
            bare: [BareSlot::default(); MEMO_BARE_SLOTS],
            qual: [QualSlot::default(); MEMO_QUAL_SLOTS],
        }
    }
}

impl<'a> ResolveCtxMemo<'a> {
    #[inline]
    pub(crate) fn with_renames(renames: &'a super::Renames) -> Self {
        ResolveCtxMemo { renames: Some(renames), ..Self::default() }
    }

    #[inline]
    pub(crate) fn is_use_alias(&self, sym: u32) -> Option<bool> {
        self.renames.map(|r| r.is_alias(sym))
    }
    #[inline]
    fn sync_epoch(&mut self, epoch: (usize, u64)) {
        match self.cache_epoch {
            Some(e) if e == epoch => {}
            None => self.cache_epoch = Some(epoch),
            Some(_) => {
                self.cache_epoch = Some(epoch);
                self.bare = [BareSlot::default(); MEMO_BARE_SLOTS];
                self.qual = [QualSlot::default(); MEMO_QUAL_SLOTS];
            }
        }
    }

    #[inline]
    fn bare_idx(tag: u8, own: u16, mod_node: u32, sym: u32) -> usize {
        let h = sym.wrapping_mul(0x9e37_79b1)
            ^ mod_node.wrapping_mul(0x85eb_ca77)
            ^ (((own as u32) << 8) | tag as u32);
        ((h ^ (h >> 16)) as usize) & (MEMO_BARE_SLOTS - 1)
    }

    #[inline]
    pub(super) fn get_bare(&mut self, epoch: (usize, u64), tag: u8, key: (u16, u32, u32, u32)) -> Option<Option<u32>> {
        self.sync_epoch(epoch);
        let sl = self.bare[Self::bare_idx(tag, key.0, key.1, key.3)];
        (sl.tag == tag && sl.sym == key.3 && sl.own == key.0 && sl.mod_node == key.1 && sl.inner_block == key.2)
            .then(|| (sl.val != NONE).then_some(sl.val))
    }

    #[inline]
    pub(super) fn put_bare(&mut self, tag: u8, key: (u16, u32, u32, u32), val: Option<u32>) {
        let idx = Self::bare_idx(tag, key.0, key.1, key.3);
        self.bare[idx] = BareSlot {
            tag,
            own: key.0,
            mod_node: key.1,
            inner_block: key.2,
            sym: key.3,
            val: val.unwrap_or(NONE),
        };
    }

    #[inline]
    fn qual_idx(own: u16, mod_node: u32, inner_block: u32, dollar: u16, last: u32) -> usize {
        let h = last.wrapping_mul(0x9e37_79b1)
            ^ mod_node.wrapping_mul(0x85eb_ca77)
            ^ inner_block.wrapping_mul(0xc2b2_ae35)
            ^ (((own as u32) << 16) | dollar as u32);
        ((h ^ (h >> 16)) as usize) & (MEMO_QUAL_SLOTS - 1)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn get_qual(
        &mut self,
        epoch: (usize, u64),
        own: u16,
        mod_node: u32,
        inner_block: u32,
        global: bool,
        dollar: u16,
        segs: &[(u32, u32)],
    ) -> Option<Option<u32>> {
        self.sync_epoch(epoch);
        let sl = self.qual[Self::qual_idx(own, mod_node, inner_block, dollar, segs[segs.len() - 1].0)];
        (sl.len as usize == segs.len()
            && sl.global == global
            && sl.own == own
            && sl.dollar == dollar
            && sl.mod_node == mod_node
            && sl.inner_block == inner_block
            && segs.iter().enumerate().all(|(i, &(s, _))| sl.segs[i] == s))
        .then(|| (sl.val != NONE).then_some(sl.val))
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn put_qual(
        &mut self,
        own: u16,
        mod_node: u32,
        inner_block: u32,
        global: bool,
        dollar: u16,
        segs: &[(u32, u32)],
        val: Option<u32>,
    ) {
        let idx = Self::qual_idx(own, mod_node, inner_block, dollar, segs[segs.len() - 1].0);
        self.qual[idx] = QualSlot {
            len: segs.len() as u8,
            global,
            own,
            dollar,
            mod_node,
            inner_block,
            segs: segs_to_arr4(segs),
            val: val.unwrap_or(NONE),
        };
    }
}
