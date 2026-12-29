//! Elastic Hashing, Funnel Hashing (Farach-Colton, Krapivin, Kuszmaul, 2025), and relocatable
//! zero-copy CRC32C-verified [`MmapElasticTable`] + BLAKE3-256 hashing for Concorde² (`R-4`).
//!
//! - [`ElasticMap`]: geometrically shrinking power-of-two levels (`A_0, A_1, ...`) with two-level
//!   elastic probe budgets achieving `O(1)` expected probes and `O(log(1 / δ))` worst-case probes
//!   at 95%–98% load factor without element reordering.
//! - [`FunnelMap`]: geometrically shrinking 8-slot cache-line buckets with SWAR tag matching plus
//!   a two-choice + open-addressing overflow region (`A_special`), giving strictly bounded
//!   worst-case probes on both positive and negative lookups at 95%–98% load factor.
//! - [`MmapElasticTable`]: relocatable, little-endian, CRC32C-verified zero-copy POD view over
//!   `&[u8]` (`mmap` / `SharedBytes`) for `~/.concorde/store`, `TypeWorld`, `World`, and
//!   `~/.concorde/lemmas.db`.
//! - [`crc32c`] (ARM64 hardware CRC32C with portable fallback) and [`Blake3Hasher`] /
//!   [`blake3_hash`] (spec-exact BLAKE3-256 with zero external crate dependencies).

use std::borrow::Borrow;
use std::hash::{Hash, Hasher};

// ---------------------------------------------------------------------------
// Hardware-accelerated CRC32C (Castagnoli, 0x82F6_3B78)
// ---------------------------------------------------------------------------

fn crc32c_sw(mut crc: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0x82F6_3B78 & mask);
        }
    }
    crc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc32c_aarch64(mut crc: u32, mut bytes: &[u8]) -> u32 {
    use std::arch::aarch64::{__crc32cb, __crc32cd, __crc32ch, __crc32cw};
    while bytes.len() >= 8 {
        let w = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        crc = __crc32cd(crc, w);
        bytes = &bytes[8..];
    }
    if bytes.len() >= 4 {
        let w = u32::from_le_bytes(bytes[..4].try_into().unwrap());
        crc = __crc32cw(crc, w);
        bytes = &bytes[4..];
    }
    if bytes.len() >= 2 {
        let w = u16::from_le_bytes(bytes[..2].try_into().unwrap());
        crc = __crc32ch(crc, w);
        bytes = &bytes[2..];
    }
    if let Some(&b) = bytes.first() {
        crc = __crc32cb(crc, b);
    }
    crc
}

/// Updates a running CRC32C accumulator (pass `!0u32` initially and invert `!crc` at the end).
#[inline]
pub fn crc32c_update(crc: u32, bytes: &[u8]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("crc") {
            // SAFETY: runtime feature check confirmed `FEAT_CRC32` is present.
            return unsafe { crc32c_aarch64(crc, bytes) };
        }
    }
    crc32c_sw(crc, bytes)
}

/// Computes the standard CRC32C (Castagnoli) checksum of `bytes`.
#[inline]
pub fn crc32c(bytes: &[u8]) -> u32 {
    !crc32c_update(!0u32, bytes)
}

// ---------------------------------------------------------------------------
// Spec-exact BLAKE3-256 (zero external dependencies)
// ---------------------------------------------------------------------------

const B3_OUT_LEN: usize = 32;
const B3_BLOCK_LEN: usize = 64;
const B3_CHUNK_LEN: usize = 1024;
const B3_CHUNK_START: u32 = 1 << 0;
const B3_CHUNK_END: u32 = 1 << 1;
const B3_PARENT: u32 = 1 << 2;
const B3_ROOT: u32 = 1 << 3;

const B3_IV: [u32; 8] =
    [0x6A09_E667, 0xBB67_AE85, 0x3C6E_F372, 0xA54F_F53A, 0x510E_527F, 0x9B05_688C, 0x1F83_D9AB, 0x5BE0_CD19];

#[inline(always)]
fn b3_g(st: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    st[a] = st[a].wrapping_add(st[b]).wrapping_add(mx);
    st[d] = (st[d] ^ st[a]).rotate_right(16);
    st[c] = st[c].wrapping_add(st[d]);
    st[b] = (st[b] ^ st[c]).rotate_right(12);
    st[a] = st[a].wrapping_add(st[b]).wrapping_add(my);
    st[d] = (st[d] ^ st[a]).rotate_right(8);
    st[c] = st[c].wrapping_add(st[d]);
    st[b] = (st[b] ^ st[c]).rotate_right(7);
}

#[inline(always)]
fn b3_round(st: &mut [u32; 16], m: &[u32; 16]) {
    b3_g(st, 0, 4, 8, 12, m[0], m[1]);
    b3_g(st, 1, 5, 9, 13, m[2], m[3]);
    b3_g(st, 2, 6, 10, 14, m[4], m[5]);
    b3_g(st, 3, 7, 11, 15, m[6], m[7]);
    b3_g(st, 0, 5, 10, 15, m[8], m[9]);
    b3_g(st, 1, 6, 11, 12, m[10], m[11]);
    b3_g(st, 2, 7, 8, 13, m[12], m[13]);
    b3_g(st, 3, 4, 9, 14, m[14], m[15]);
}

#[inline(always)]
fn b3_permute(m: [u32; 16]) -> [u32; 16] {
    [
        m[2], m[6], m[3], m[10], m[7], m[0], m[4], m[13],
        m[1], m[11], m[12], m[5], m[9], m[14], m[15], m[8],
    ]
}

#[inline(always)]
fn b3_compress(cv: &[u32; 8], block_words: &[u32; 16], counter: u64, block_len: u32, flags: u32) -> [u32; 16] {
    let mut st = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        B3_IV[0],
        B3_IV[1],
        B3_IV[2],
        B3_IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];
    let mut m = *block_words;
    b3_round(&mut st, &m);
    m = b3_permute(m);
    b3_round(&mut st, &m);
    m = b3_permute(m);
    b3_round(&mut st, &m);
    m = b3_permute(m);
    b3_round(&mut st, &m);
    m = b3_permute(m);
    b3_round(&mut st, &m);
    m = b3_permute(m);
    b3_round(&mut st, &m);
    m = b3_permute(m);
    b3_round(&mut st, &m);
    for i in 0..8 {
        st[i] ^= st[i + 8];
        st[i + 8] ^= cv[i];
    }
    st
}

#[inline(always)]
fn b3_first_8(words: [u32; 16]) -> [u32; 8] {
    [words[0], words[1], words[2], words[3], words[4], words[5], words[6], words[7]]
}

#[inline(always)]
fn b3_words_from_le(block: &[u8]) -> [u32; 16] {
    debug_assert!(block.len() >= B3_BLOCK_LEN);
    let mut w = [0u32; 16];
    for (i, dst) in w.iter_mut().enumerate() {
        let off = i * 4;
        *dst = u32::from_le_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
    }
    w
}

/// Compresses one complete 1024-byte BLAKE3 chunk directly from `chunk` into its 8-word chaining value.
#[inline]
fn b3_hash_full_chunk(chunk: &[u8], counter: u64) -> [u32; 8] {
    debug_assert_eq!(chunk.len(), B3_CHUNK_LEN);
    let mut cv = B3_IV;
    for b in 0..16 {
        let words = b3_words_from_le(&chunk[b * B3_BLOCK_LEN..]);
        let flags = if b == 0 {
            B3_CHUNK_START
        } else if b == 15 {
            B3_CHUNK_END
        } else {
            0
        };
        cv = b3_first_8(b3_compress(&cv, &words, counter, B3_BLOCK_LEN as u32, flags));
    }
    cv
}

struct B3Output {
    cv: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
}

impl B3Output {
    fn chaining_value(&self) -> [u32; 8] {
        b3_first_8(b3_compress(&self.cv, &self.block_words, self.counter, self.block_len, self.flags))
    }

    fn root_hash(&self) -> [u8; B3_OUT_LEN] {
        let words = b3_compress(&self.cv, &self.block_words, 0, self.block_len, self.flags | B3_ROOT);
        let mut out = [0u8; B3_OUT_LEN];
        for (i, w) in words[..8].iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

struct B3ChunkState {
    cv: [u32; 8],
    chunk_counter: u64,
    buf: [u8; B3_BLOCK_LEN],
    buf_len: u8,
    blocks_compressed: u8,
}

impl B3ChunkState {
    fn new(chunk_counter: u64) -> Self {
        Self { cv: B3_IV, chunk_counter, buf: [0; B3_BLOCK_LEN], buf_len: 0, blocks_compressed: 0 }
    }

    fn len(&self) -> usize {
        B3_BLOCK_LEN * (self.blocks_compressed as usize) + (self.buf_len as usize)
    }

    fn start_flag(&self) -> u32 {
        if self.blocks_compressed == 0 { B3_CHUNK_START } else { 0 }
    }

    fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if self.buf_len as usize == B3_BLOCK_LEN {
                let words = b3_words_from_le(&self.buf);
                self.cv = b3_first_8(b3_compress(
                    &self.cv,
                    &words,
                    self.chunk_counter,
                    B3_BLOCK_LEN as u32,
                    self.start_flag(),
                ));
                self.blocks_compressed += 1;
                self.buf = [0; B3_BLOCK_LEN];
                self.buf_len = 0;
            }
            let take = (B3_BLOCK_LEN - self.buf_len as usize).min(input.len());
            self.buf[self.buf_len as usize..self.buf_len as usize + take].copy_from_slice(&input[..take]);
            self.buf_len += take as u8;
            input = &input[take..];
        }
    }

    fn output(&self) -> B3Output {
        B3Output {
            cv: self.cv,
            block_words: b3_words_from_le(&self.buf),
            counter: self.chunk_counter,
            block_len: self.buf_len as u32,
            flags: self.start_flag() | B3_CHUNK_END,
        }
    }
}

fn b3_parent_output(left: [u32; 8], right: [u32; 8]) -> B3Output {
    let mut block_words = [0u32; 16];
    block_words[..8].copy_from_slice(&left);
    block_words[8..].copy_from_slice(&right);
    B3Output { cv: B3_IV, block_words, counter: 0, block_len: B3_BLOCK_LEN as u32, flags: B3_PARENT }
}

/// Streaming BLAKE3-256 hasher (spec-exact, zero external dependencies).
pub struct Blake3Hasher {
    chunk: B3ChunkState,
    cv_stack: [[u32; 8]; 54],
    cv_stack_len: u8,
}

impl Default for Blake3Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Blake3Hasher {
    pub fn new() -> Self {
        Self { chunk: B3ChunkState::new(0), cv_stack: [[0; 8]; 54], cv_stack_len: 0 }
    }

    fn push_cv(&mut self, cv: [u32; 8]) {
        self.cv_stack[self.cv_stack_len as usize] = cv;
        self.cv_stack_len += 1;
    }

    fn pop_cv(&mut self) -> [u32; 8] {
        self.cv_stack_len -= 1;
        self.cv_stack[self.cv_stack_len as usize]
    }

    fn add_chunk_cv(&mut self, mut new_cv: [u32; 8], mut total_chunks: u64) {
        while total_chunks & 1 == 0 {
            let left = self.pop_cv();
            new_cv = b3_parent_output(left, new_cv).chaining_value();
            total_chunks >>= 1;
        }
        self.push_cv(new_cv);
    }

    pub fn update(&mut self, mut input: &[u8]) -> &mut Self {
        while !input.is_empty() {
            if self.chunk.len() == B3_CHUNK_LEN {
                let cv = self.chunk.output().chaining_value();
                let total_chunks = self.chunk.chunk_counter + 1;
                self.add_chunk_cv(cv, total_chunks);
                self.chunk = B3ChunkState::new(total_chunks);
            }
            let take = (B3_CHUNK_LEN - self.chunk.len()).min(input.len());
            self.chunk.update(&input[..take]);
            input = &input[take..];
        }
        self
    }

    /// Parallel streaming update across `concorde_cpu::shared_pool()` for large inputs (`>= 64 KiB`),
    /// producing bit-exact identical BLAKE3-256 digests to [`Blake3Hasher::update`].
    ///
    /// Must only be called from top-level code (not from inside a `shared_pool()` worker).
    pub fn update_parallel(&mut self, mut input: &[u8]) -> &mut Self {
        const PAR_MIN_BYTES: usize = 64 * B3_CHUNK_LEN;
        const SLAB_CHUNKS: usize = 64;
        if input.len() < PAR_MIN_BYTES || concorde_cpu::shared_pool().threads() <= 1 {
            return self.update(input);
        }
        // Finish any partially filled chunk so the parallel region begins cleanly on a chunk boundary.
        if self.chunk.len() > 0 {
            let need = B3_CHUNK_LEN - self.chunk.len();
            if need > 0 {
                self.chunk.update(&input[..need]);
                input = &input[need..];
            }
            if !input.is_empty() {
                let cv = self.chunk.output().chaining_value();
                let total_chunks = self.chunk.chunk_counter + 1;
                self.add_chunk_cv(cv, total_chunks);
                self.chunk = B3ChunkState::new(total_chunks);
            }
        }
        if input.len() <= B3_CHUNK_LEN {
            return self.update(input);
        }
        // Keep at least 1 trailing byte (up to 1024 bytes when aligned) for `self.chunk` so a final
        // chunk is never prematurely pushed as non-root.
        let full_chunks = (input.len() - 1) / B3_CHUNK_LEN;
        let base_counter = self.chunk.chunk_counter;
        let mut cvs = vec![[0u32; 8]; full_chunks];
        let n_slabs = full_chunks.div_ceil(SLAB_CHUNKS);
        let cvs_ptr = cvs.as_mut_ptr() as usize;
        concorde_cpu::shared_pool().for_each_claimed(n_slabs, 0, |si| {
            let lo = si * SLAB_CHUNKS;
            let hi = (lo + SLAB_CHUNKS).min(full_chunks);
            // SAFETY: `for_each_claimed` assigns each slab `si` to at most one worker, so `lo..hi` is disjoint.
            let dst = unsafe { std::slice::from_raw_parts_mut((cvs_ptr as *mut [u32; 8]).add(lo), hi - lo) };
            for (j, slot) in dst.iter_mut().enumerate() {
                let c = lo + j;
                let off = c * B3_CHUNK_LEN;
                *slot = b3_hash_full_chunk(&input[off..off + B3_CHUNK_LEN], base_counter + c as u64);
            }
        });
        for (c, cv) in cvs.into_iter().enumerate() {
            self.add_chunk_cv(cv, base_counter + c as u64 + 1);
        }
        self.chunk = B3ChunkState::new(base_counter + full_chunks as u64);
        self.update(&input[full_chunks * B3_CHUNK_LEN..])
    }

    pub fn update_u32(&mut self, v: u32) -> &mut Self {
        self.update(&v.to_le_bytes())
    }

    pub fn update_u64(&mut self, v: u64) -> &mut Self {
        self.update(&v.to_le_bytes())
    }

    pub fn update_len_bytes(&mut self, b: &[u8]) -> &mut Self {
        self.update_u64(b.len() as u64).update(b)
    }

    pub fn finalize(&self) -> [u8; B3_OUT_LEN] {
        let mut output = self.chunk.output();
        let mut parent_remaining = self.cv_stack_len as usize;
        while parent_remaining > 0 {
            parent_remaining -= 1;
            output = b3_parent_output(self.cv_stack[parent_remaining], output.chaining_value());
        }
        output.root_hash()
    }
}

/// Computes the standard BLAKE3-256 digest of `data`.
pub fn blake3_hash(data: &[u8]) -> [u8; B3_OUT_LEN] {
    let mut h = Blake3Hasher::new();
    h.update(data);
    h.finalize()
}

/// Computes the standard BLAKE3-256 digest of `data` in parallel across `concorde_cpu::shared_pool()`.
///
/// Must only be called from top-level code (not from inside a `shared_pool()` worker).
pub fn blake3_hash_parallel(data: &[u8]) -> [u8; B3_OUT_LEN] {
    let mut h = Blake3Hasher::new();
    h.update_parallel(data);
    h.finalize()
}

// ---------------------------------------------------------------------------
// Deterministic Hash Mixing & Probe Telemetry
// ---------------------------------------------------------------------------

const DEFAULT_LOAD_FACTOR: f64 = 0.95;
const MIN_LOAD_FACTOR: f64 = 0.50;
const MAX_LOAD_FACTOR: f64 = 0.99;

/// Deterministic 64-bit salts for up to 32 levels (golden-ratio multiples mixed via SplitMix64).
const LEVEL_SALTS: [u64; 32] = [
    0x9E37_79B9_7F4A_7C15,
    0xBF58_476D_1CE4_E5B9,
    0x94D0_49BB_1331_11EB,
    0xD6E8_FEB8_6659_FD93,
    0xA076_1D64_78BD_642F,
    0xE703_7ED1_A0B4_28DB,
    0x8EBC_6AF0_9C88_C6E3,
    0x5899_65CC_7537_4CC3,
    0x1D8E_4E27_C47D_124F,
    0xEB44_ACCA_B455_D165,
    0x7FB5_D329_728E_A185,
    0x4F1B_BCDC_BFA5_4005,
    0xC4CE_B9FE_1A85_EC53,
    0xFF51_AFD7_ED55_8CCD,
    0x62A9_D9ED_7997_05F5,
    0xCB24_D0A5_C88C_35B3,
    0x517C_C1B7_2722_0A95,
    0x2545_F491_4F6C_DD1D,
    0x9E37_79B9_243F_6A88,
    0xB7E1_5162_8AED_2A6B,
    0x3C6E_F372_FE94_F82B,
    0xA54F_F53A_5F1D_36F1,
    0x510E_527F_ADE6_82D1,
    0x9B05_688C_2B3E_6C1F,
    0x1F83_D9AB_FB41_BD6B,
    0x5BE0_CD19_137E_2179,
    0x6A09_E667_F3BC_C908,
    0xBB67_AE85_84CA_A73B,
    0x428A_2F98_D728_AE22,
    0x7137_4491_23EF_65CD,
    0xB5C0_FBCF_EC4D_3B2F,
    0xE9B5_DBA5_8189_DBBC,
];

#[inline(always)]
pub(crate) fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline(always)]
fn hash_key<K: Hash + ?Sized>(key: &K, seed: u64) -> u64 {
    let mut h = concorde_cpu::Fx::default();
    key.hash(&mut h);
    mix64(h.finish() ^ seed)
}

#[inline(always)]
fn hash_u64_key(key: u64, seed: u64) -> u64 {
    mix64(key.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seed)
}

#[inline(always)]
fn tag_of(h: u64) -> u8 {
    ((h >> 56) as u8) | 1
}

/// Probe and density statistics reported by [`ElasticMap`], [`FunnelMap`], and [`MmapElasticTable`].
#[derive(Clone, Debug, Default)]
pub struct ProbeStats {
    pub len: usize,
    pub total_slots: usize,
    pub load_factor: f64,
    pub num_levels: usize,
    pub avg_hit_probes: f64,
    pub max_hit_probes: usize,
    pub max_miss_probes: usize,
}

// ---------------------------------------------------------------------------
// 1. Elastic Hashing (`ElasticMap<K, V>`)
// ---------------------------------------------------------------------------

const ELASTIC_GROUP: usize = 8;

/// SWAR helper: returns a bitmask where bit `8 * lane + 7` is set iff byte `lane` of `word` equals `needle`.
#[inline(always)]
fn swar_match_byte(word: u64, needle: u8) -> u64 {
    let x = word ^ u64::from_ne_bytes([needle; 8]);
    x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080
}

#[derive(Clone, Copy, Debug)]
struct ElasticLevel {
    offset: usize,
    cap: usize,
    n_groups: usize,
    occupied: usize,
    max_probe: usize,
    salt: u64,
}

/// Plans exact geometrically shrinking levels (`A_0 ≈ N/2, A_1 ≈ N/4, A_2 ≈ N/8, ...`) of 8-slot
/// SWAR cache-line groups summing to `>= min_slots` for exact 95%–98% density without power-of-two bloat.
fn plan_elastic_levels(min_slots: usize, seed: u64) -> (Vec<ElasticLevel>, usize) {
    let min_groups = 2usize;
    let total_groups = min_slots.max(64).div_ceil(ELASTIC_GROUP).max(min_groups * 4);
    let mut group_counts = Vec::new();
    let mut rem = total_groups;

    while rem > 0 && group_counts.len() < 12 {
        let ng = if rem <= min_groups * 2 || group_counts.len() == 11 { rem } else { (rem / 2).max(min_groups) };
        group_counts.push(ng);
        rem -= ng;
    }

    let mut levels = Vec::with_capacity(group_counts.len());
    let mut offset = 0usize;
    for (i, n_groups) in group_counts.into_iter().enumerate() {
        let cap = n_groups * ELASTIC_GROUP;
        levels.push(ElasticLevel {
            offset,
            cap,
            n_groups,
            occupied: 0,
            max_probe: 0,
            salt: mix64(LEVEL_SALTS[i % LEVEL_SALTS.len()] ^ seed),
        });
        offset += cap;
    }
    (levels, offset)
}

#[inline(always)]
fn level_group_start(h: u64, salt: u64, n_groups: usize) -> usize {
    fast_mod(mix64(h ^ salt), n_groups)
}

#[inline(always)]
fn next_group(g: usize, n_groups: usize) -> usize {
    let n = g + 1;
    if n == n_groups { 0 } else { n }
}

/// Farach-Colton / Krapivin / Kuszmaul (2025) **Elastic Hash Table**.
///
/// Partitions storage into geometrically shrinking power-of-two levels `A_0, A_1, ...` and uses
/// adaptive two-level probe budgets so entries **never move** once placed while sustaining
/// `O(1)` expected probes and `O(log(1 / δ))` worst-case probes at **95%–98% load factor**.
#[derive(Clone, Debug)]
pub struct ElasticMap<K, V> {
    levels: Vec<ElasticLevel>,
    tags: Vec<u8>,
    slots: Vec<Option<(K, V)>>,
    len: usize,
    frontier: usize,
    max_load: f64,
    seed: u64,
}

impl<K: Eq + Hash, V> Default for ElasticMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Eq + Hash, V> ElasticMap<K, V> {
    pub fn new() -> Self {
        Self::with_capacity_and_load(0, DEFAULT_LOAD_FACTOR)
    }

    pub fn with_capacity(expected_items: usize) -> Self {
        Self::with_capacity_and_load(expected_items, DEFAULT_LOAD_FACTOR)
    }

    /// Creates an [`ElasticMap`] sized to hold `expected_items` at `max_load_factor` (clamped to
    /// `0.50..=0.99`, default `0.95`).
    pub fn with_capacity_and_load(expected_items: usize, max_load_factor: f64) -> Self {
        let max_load = max_load_factor.clamp(MIN_LOAD_FACTOR, MAX_LOAD_FACTOR);
        let seed = 0x4343_454C_4153_5431u64;
        if expected_items == 0 {
            return Self {
                levels: Vec::new(),
                tags: Vec::new(),
                slots: Vec::new(),
                len: 0,
                frontier: 0,
                max_load,
                seed,
            };
        }
        let min_slots = ((expected_items as f64) / max_load).ceil() as usize;
        Self::with_total_slots(min_slots, max_load, seed)
    }

    fn with_total_slots(min_slots: usize, max_load: f64, seed: u64) -> Self {
        let (levels, total) = plan_elastic_levels(min_slots, seed);
        let mut slots = Vec::with_capacity(total);
        slots.resize_with(total, || None);
        Self { levels, tags: vec![0u8; total], slots, len: 0, frontier: 0, max_load, seed }
    }

    /// Builds a dense [`ElasticMap`] from an exact-size iterator at `max_load_factor` (e.g. `0.95` or `0.98`).
    pub fn from_iter_dense<I>(iter: I, max_load_factor: f64) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
    {
        let items: Vec<(K, V)> = iter.into_iter().collect();
        let mut map = Self::with_capacity_and_load(items.len(), max_load_factor);
        for (k, v) in items {
            map.insert(k, v);
        }
        map
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn load_factor(&self) -> f64 {
        if self.slots.is_empty() { 0.0 } else { self.len as f64 / self.slots.len() as f64 }
    }

    #[inline]
    pub fn num_levels(&self) -> usize {
        self.levels.len()
    }

    #[inline(always)]
    fn group_word(&self, base: usize) -> u64 {
        u64::from_le_bytes(self.tags[base..base + ELASTIC_GROUP].try_into().unwrap())
    }

    fn find_slot<Q>(&self, key: &Q) -> Option<usize>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        if self.len == 0 {
            return None;
        }
        let h = hash_key(key, self.seed);
        let tag = tag_of(h);
        // Pass 1 (primary fast path): probe step 0 of each geometrically shrinking level
        // (hits ~90%+ of keys in ~1.8 average cache-line probes even at 98% load).
        for lvl in &self.levels {
            if lvl.max_probe == 0 {
                continue;
            }
            let g = level_group_start(h, lvl.salt, lvl.n_groups);
            let base = lvl.offset + g * ELASTIC_GROUP;
            let mut mask = swar_match_byte(self.group_word(base), tag);
            while mask != 0 {
                let lane = (mask.trailing_zeros() as usize) >> 3;
                let idx = base + lane;
                if let Some((k, _)) = &self.slots[idx]
                    && k.borrow() == key
                {
                    return Some(idx);
                }
                mask &= mask - 1;
            }
        }
        // Pass 2 (elastic overflow tail): probe steps 1..lvl.max_probe for levels that overflowed.
        for lvl in &self.levels {
            if lvl.max_probe <= 1 {
                continue;
            }
            let mut g = next_group(level_group_start(h, lvl.salt, lvl.n_groups), lvl.n_groups);
            for _ in 1..lvl.max_probe {
                let base = lvl.offset + g * ELASTIC_GROUP;
                let mut mask = swar_match_byte(self.group_word(base), tag);
                while mask != 0 {
                    let lane = (mask.trailing_zeros() as usize) >> 3;
                    let idx = base + lane;
                    if let Some((k, _)) = &self.slots[idx]
                        && k.borrow() == key
                    {
                        return Some(idx);
                    }
                    mask &= mask - 1;
                }
                g = next_group(g, lvl.n_groups);
            }
        }
        None
    }

    #[inline]
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let idx = self.find_slot(key)?;
        self.slots[idx].as_ref().map(|(_, v)| v)
    }

    #[inline]
    pub fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let idx = self.find_slot(key)?;
        self.slots[idx].as_mut().map(|(_, v)| v)
    }

    #[inline]
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.find_slot(key).is_some()
    }

    fn ensure_room(&mut self) {
        if self.slots.is_empty() {
            *self = Self::with_total_slots(64, self.max_load, self.seed);
            return;
        }
        let next_load = (self.len + 1) as f64 / self.slots.len() as f64;
        if next_load > self.max_load || self.len >= self.slots.len() {
            let new_min = ((self.slots.len() * 2) as f64).ceil() as usize;
            let mut grown = Self::with_total_slots(new_min, self.max_load, self.seed);
            for slot in self.slots.drain(..) {
                if let Some((k, v)) = slot {
                    grown.insert_unique_prechecked(k, v);
                }
            }
            *self = grown;
        }
    }

    /// Inserts `(key, val)`, replacing and returning any prior value for `key`.
    pub fn insert(&mut self, key: K, val: V) -> Option<V> {
        if let Some(idx) = self.find_slot(&key) {
            let slot = self.slots[idx].as_mut().expect("occupied slot");
            return Some(std::mem::replace(&mut slot.1, val));
        }
        self.ensure_room();
        self.insert_unique_prechecked(key, val);
        None
    }

    /// Fast insertion when the caller guarantees `key` is not yet in the map (skips duplicate probe).
    pub fn insert_unique(&mut self, key: K, val: V) {
        self.ensure_room();
        self.insert_unique_prechecked(key, val);
    }

    fn try_place_in_level(
        &mut self,
        lvl_idx: usize,
        h: u64,
        tag: u8,
        budget: usize,
        key: K,
        val: V,
    ) -> Result<(), (K, V)> {
        let lvl = &mut self.levels[lvl_idx];
        if lvl.occupied >= lvl.cap {
            return Err((key, val));
        }
        let limit = budget.min(lvl.n_groups);
        let mut g = level_group_start(h, lvl.salt, lvl.n_groups);
        for step in 0..limit {
            let base = lvl.offset + g * ELASTIC_GROUP;
            let word = u64::from_le_bytes(self.tags[base..base + ELASTIC_GROUP].try_into().unwrap());
            let empty = swar_match_byte(word, 0);
            if empty != 0 {
                let lane = (empty.trailing_zeros() as usize) >> 3;
                let idx = base + lane;
                self.tags[idx] = tag;
                self.slots[idx] = Some((key, val));
                lvl.occupied += 1;
                if step + 1 > lvl.max_probe {
                    lvl.max_probe = step + 1;
                }
                self.len += 1;
                return Ok(());
            }
            g = next_group(g, lvl.n_groups);
        }
        Err((key, val))
    }

    fn insert_unique_prechecked(&mut self, key: K, val: V) {
        let h = hash_key(&key, self.seed);
        let tag = tag_of(h);
        let delta = (1.0 - self.max_load).max(0.01);
        let n_levels = self.levels.len();

        // Advance active frontier past levels whose remaining free fraction is <= delta / 2.
        while self.frontier + 1 < n_levels {
            let lvl = &self.levels[self.frontier];
            let eps = (lvl.cap - lvl.occupied) as f64 / lvl.cap as f64;
            if eps <= delta * 0.5 || lvl.occupied >= lvl.cap {
                self.frontier += 1;
            } else {
                break;
            }
        }

        let i = self.frontier;
        let mut kv = (key, val);
        let log_inv_delta = (1.0 / delta).log2().max(1.0);
        let tail_cap = (log_inv_delta * 0.75).ceil().max(3.0) as usize;
        if i + 1 < n_levels {
            let eps_i = (self.levels[i].cap - self.levels[i].occupied) as f64 / self.levels[i].cap as f64;
            let eps_next =
                (self.levels[i + 1].cap - self.levels[i + 1].occupied) as f64 / self.levels[i + 1].cap as f64;
            if eps_i > delta * 0.5 && eps_next > 0.25 {
                // Elastic two-level group budget (8 slots per SWAR group):
                // f(eps_i) = ceil(0.6 * min(log2(1 / eps_i), log2(1 / delta))).
                let log_inv_eps = (1.0 / eps_i).log2().max(0.5);
                let budget = (0.6 * log_inv_eps.min(log_inv_delta)).ceil().max(1.0) as usize;
                match self.try_place_in_level(i, h, tag, budget, kv.0, kv.1) {
                    Ok(()) => return,
                    Err(ret) => kv = ret,
                }
                match self.try_place_in_level(i + 1, h, tag, tail_cap, kv.0, kv.1) {
                    Ok(()) => return,
                    Err(ret) => kv = ret,
                }
            } else {
                match self.try_place_in_level(i, h, tag, tail_cap, kv.0, kv.1) {
                    Ok(()) => return,
                    Err(ret) => kv = ret,
                }
            }
        }

        for round_budget in [tail_cap, tail_cap * 2, usize::MAX] {
            for lvl_idx in (i..n_levels).chain(0..i) {
                let lim = round_budget.min(self.levels[lvl_idx].n_groups);
                match self.try_place_in_level(lvl_idx, h, tag, lim, kv.0, kv.1) {
                    Ok(()) => return,
                    Err(ret) => kv = ret,
                }
            }
        }
        unreachable!("ensure_room guaranteed at least one empty slot");
    }

    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.slots.iter().filter_map(|s| s.as_ref().map(|(k, v)| (k, v)))
    }

    /// Computes exact cache-line (8-slot SWAR group) probe statistics across every stored key.
    pub fn probe_stats(&self) -> ProbeStats {
        let mut total_hit = 0usize;
        let mut max_hit = 0usize;
        for (k, _) in self.iter() {
            let p = self.count_hit_probes(k);
            total_hit += p;
            max_hit = max_hit.max(p);
        }
        let max_miss: usize = self.levels.iter().map(|l| l.max_probe).sum();
        ProbeStats {
            len: self.len,
            total_slots: self.slots.len(),
            load_factor: self.load_factor(),
            num_levels: self.levels.len(),
            avg_hit_probes: if self.len == 0 { 0.0 } else { total_hit as f64 / self.len as f64 },
            max_hit_probes: max_hit,
            max_miss_probes: max_miss,
        }
    }

    fn count_hit_probes(&self, key: &K) -> usize {
        let h = hash_key(key, self.seed);
        let tag = tag_of(h);
        let mut probes = 0usize;
        for lvl in &self.levels {
            if lvl.max_probe == 0 {
                continue;
            }
            probes += 1;
            let g = level_group_start(h, lvl.salt, lvl.n_groups);
            let base = lvl.offset + g * ELASTIC_GROUP;
            let mut mask = swar_match_byte(self.group_word(base), tag);
            while mask != 0 {
                let lane = (mask.trailing_zeros() as usize) >> 3;
                let idx = base + lane;
                if let Some((k, _)) = &self.slots[idx]
                    && k == key
                {
                    return probes;
                }
                mask &= mask - 1;
            }
        }
        for lvl in &self.levels {
            if lvl.max_probe <= 1 {
                continue;
            }
            let mut g = next_group(level_group_start(h, lvl.salt, lvl.n_groups), lvl.n_groups);
            for _ in 1..lvl.max_probe {
                probes += 1;
                let base = lvl.offset + g * ELASTIC_GROUP;
                let mut mask = swar_match_byte(self.group_word(base), tag);
                while mask != 0 {
                    let lane = (mask.trailing_zeros() as usize) >> 3;
                    let idx = base + lane;
                    if let Some((k, _)) = &self.slots[idx]
                        && k == key
                    {
                        return probes;
                    }
                    mask &= mask - 1;
                }
                g = next_group(g, lvl.n_groups);
            }
        }
        probes
    }

    /// Builds a dense [`ElasticMap`] from a known-unique iterator without duplicate-key probes.
    pub fn from_unique_iter_dense<I>(iter: I, max_load_factor: f64) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        I::IntoIter: ExactSizeIterator,
    {
        let it = iter.into_iter();
        let mut map = Self::with_capacity_and_load(it.len(), max_load_factor);
        for (k, v) in it {
            map.insert_unique(k, v);
        }
        map
    }
}

impl<K: Eq + Hash, V: PartialEq> PartialEq for ElasticMap<K, V> {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len && self.iter().all(|(k, v)| other.get(k) == Some(v))
    }
}

impl<K: Eq + Hash, V: Eq> Eq for ElasticMap<K, V> {}

impl<K: Eq + Hash, V> FromIterator<(K, V)> for ElasticMap<K, V> {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(iter: I) -> Self {
        Self::from_iter_dense(iter, DEFAULT_LOAD_FACTOR)
    }
}

impl<K: Eq + Hash, V> Extend<(K, V)> for ElasticMap<K, V> {
    fn extend<I: IntoIterator<Item = (K, V)>>(&mut self, iter: I) {
        for (k, v) in iter {
            self.insert(k, v);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Funnel Hashing (`FunnelMap<K, V>`) with SWAR 8-slot Cache-Line Buckets
// ---------------------------------------------------------------------------

const FUNNEL_BETA: usize = 8;

#[derive(Clone, Copy, Debug)]
struct FunnelLevel {
    offset: usize,
    n_buckets: usize,
    salt: u64,
    used: usize,
}

/// Fast unbiased range reduction `floor(hash * n / 2^64)` (Lemire multiply-high).
#[inline(always)]
fn fast_mod(h: u64, n: usize) -> usize {
    (((h as u128) * (n as u128)) >> 64) as usize
}

/// Farach-Colton / Krapivin / Kuszmaul (2025) **Funnel Hash Table**.
///
/// Organizes primary storage into `α` geometrically shrinking levels of contiguous 8-slot
/// buckets (1 cache line per level, SWAR 8-byte tag match) backed by a two-choice + uniform
/// special overflow region `A_special`, providing strictly bounded worst-case lookups at
/// **95%–98% load factor** without element reordering.
#[derive(Clone, Debug)]
pub struct FunnelMap<K, V> {
    levels: Vec<FunnelLevel>,
    special_buckets_off: usize,
    special_n_buckets: usize,
    special_probe_off: usize,
    special_probe_cap: usize,
    special_probe_mask: usize,
    special_probe_max: usize,
    special_used: usize,
    tags: Vec<u8>,
    slots: Vec<Option<(K, V)>>,
    len: usize,
    max_load: f64,
    seed: u64,
}

impl<K: Eq + Hash, V> Default for FunnelMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Eq + Hash, V> FunnelMap<K, V> {
    pub fn new() -> Self {
        Self::with_capacity_and_load(0, DEFAULT_LOAD_FACTOR)
    }

    pub fn with_capacity(expected_items: usize) -> Self {
        Self::with_capacity_and_load(expected_items, DEFAULT_LOAD_FACTOR)
    }

    pub fn with_capacity_and_load(expected_items: usize, max_load_factor: f64) -> Self {
        let max_load = max_load_factor.clamp(MIN_LOAD_FACTOR, MAX_LOAD_FACTOR);
        let seed = 0x4343_4655_4E4E_454Cu64;
        if expected_items == 0 {
            return Self {
                levels: Vec::new(),
                special_buckets_off: 0,
                special_n_buckets: 0,
                special_probe_off: 0,
                special_probe_cap: 0,
                special_probe_mask: 0,
                special_probe_max: 0,
                special_used: 0,
                tags: Vec::new(),
                slots: Vec::new(),
                len: 0,
                max_load,
                seed,
            };
        }
        let min_slots = ((expected_items as f64) / max_load).ceil() as usize;
        Self::with_total_slots(min_slots, max_load, seed)
    }

    fn with_total_slots(min_slots: usize, max_load: f64, seed: u64) -> Self {
        let delta = (1.0 - max_load).max(0.015);
        let target = min_slots.max(128).div_ceil(FUNNEL_BETA) * FUNNEL_BETA;
        // Reserve ~3*delta/4 of capacity (minimum 32 slots) for `A_special` (half two-choice buckets, half probe).
        let special_probe_cap = ((target as f64 * (delta * 0.45)).ceil() as usize).max(16).next_power_of_two();
        let special_n_buckets = (((target as f64 * (delta * 0.35)).ceil() as usize).div_ceil(FUNNEL_BETA)).max(2);
        let special_total = special_n_buckets * FUNNEL_BETA + special_probe_cap;
        let primary_target = target.saturating_sub(special_total).max(FUNNEL_BETA * 4);
        let primary_buckets = primary_target.div_ceil(FUNNEL_BETA);

        // Alpha geometrically shrinking levels with ratio 1/2 (`b_0 ≈ primary_buckets / 2`),
        // achieving ~1.8–2.1 average cache-line probes and O(log(1/δ)) worst-case probes at 95%–98%.
        let alpha = ((2.0 * (1.0 / delta).log2()).ceil() as usize).clamp(4, 12);
        let mut weights = Vec::with_capacity(alpha);
        let mut w = 1.0f64;
        let mut w_sum = 0.0f64;
        for _ in 0..alpha {
            weights.push(w);
            w_sum += w;
            w *= 0.5;
        }
        let mut levels = Vec::with_capacity(alpha);
        let mut offset = 0usize;
        let mut used_buckets = 0usize;
        for (i, &wi) in weights.iter().enumerate() {
            let remaining = primary_buckets.saturating_sub(used_buckets);
            if remaining == 0 {
                break;
            }
            let nb = if i + 1 == weights.len() {
                remaining
            } else {
                ((primary_buckets as f64 * wi / w_sum).round() as usize).clamp(1, remaining)
            };
            levels.push(FunnelLevel {
                offset,
                n_buckets: nb,
                salt: mix64(LEVEL_SALTS[i % LEVEL_SALTS.len()] ^ seed),
                used: 0,
            });
            offset += nb * FUNNEL_BETA;
            used_buckets += nb;
        }
        let special_buckets_off = offset;
        let special_probe_off = special_buckets_off + special_n_buckets * FUNNEL_BETA;
        let total = special_probe_off + special_probe_cap;

        let mut slots = Vec::with_capacity(total);
        slots.resize_with(total, || None);
        Self {
            levels,
            special_buckets_off,
            special_n_buckets,
            special_probe_off,
            special_probe_cap,
            special_probe_mask: special_probe_cap - 1,
            special_probe_max: 0,
            special_used: 0,
            tags: vec![0u8; total],
            slots,
            len: 0,
            max_load,
            seed,
        }
    }

    pub fn from_iter_dense<I>(iter: I, max_load_factor: f64) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
    {
        let items: Vec<(K, V)> = iter.into_iter().collect();
        let mut map = Self::with_capacity_and_load(items.len(), max_load_factor);
        for (k, v) in items {
            map.insert(k, v);
        }
        map
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn load_factor(&self) -> f64 {
        if self.slots.is_empty() { 0.0 } else { self.len as f64 / self.slots.len() as f64 }
    }

    #[inline]
    pub fn num_levels(&self) -> usize {
        self.levels.len()
    }

    #[inline]
    fn bucket_word(&self, base: usize) -> u64 {
        u64::from_le_bytes(self.tags[base..base + FUNNEL_BETA].try_into().unwrap())
    }

    fn search_bucket<Q>(&self, base: usize, tag: u8, key: &Q) -> Option<usize>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let mut mask = swar_match_byte(self.bucket_word(base), tag);
        while mask != 0 {
            let lane = (mask.trailing_zeros() as usize) >> 3;
            let idx = base + lane;
            if let Some((k, _)) = &self.slots[idx]
                && k.borrow() == key
            {
                return Some(idx);
            }
            mask &= mask - 1;
        }
        None
    }

    fn first_empty_in_bucket(&self, base: usize) -> Option<usize> {
        let mask = swar_match_byte(self.bucket_word(base), 0);
        (mask != 0).then(|| base + ((mask.trailing_zeros() as usize) >> 3))
    }

    fn bucket_occupancy(&self, base: usize) -> usize {
        let empty = swar_match_byte(self.bucket_word(base), 0).count_ones() as usize;
        FUNNEL_BETA - empty
    }

    fn find_slot<Q>(&self, key: &Q) -> Option<usize>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        if self.len == 0 {
            return None;
        }
        let h = hash_key(key, self.seed);
        let tag = tag_of(h);
        for lvl in &self.levels {
            if lvl.used == 0 {
                continue;
            }
            let b = fast_mod(mix64(h ^ lvl.salt), lvl.n_buckets);
            if let Some(idx) = self.search_bucket(lvl.offset + b * FUNNEL_BETA, tag, key) {
                return Some(idx);
            }
        }
        if self.special_used > 0 {
            let b0 = fast_mod(mix64(h ^ LEVEL_SALTS[29]), self.special_n_buckets);
            let b1 = fast_mod(mix64(h ^ LEVEL_SALTS[30]), self.special_n_buckets);
            if let Some(idx) = self.search_bucket(self.special_buckets_off + b0 * FUNNEL_BETA, tag, key) {
                return Some(idx);
            }
            if b1 != b0
                && let Some(idx) = self.search_bucket(self.special_buckets_off + b1 * FUNNEL_BETA, tag, key)
            {
                return Some(idx);
            }
            if self.special_probe_max > 0 {
                let lh = mix64(h ^ LEVEL_SALTS[31]);
                let mut pos = (lh as usize) & self.special_probe_mask;
                let h2 = ((((lh >> 32) as usize) | 1) & self.special_probe_mask).max(1);
                for _ in 0..self.special_probe_max {
                    let idx = self.special_probe_off + pos;
                    if self.tags[idx] == tag
                        && let Some((k, _)) = &self.slots[idx]
                        && k.borrow() == key
                    {
                        return Some(idx);
                    }
                    pos = pos.wrapping_add(h2) & self.special_probe_mask;
                }
            }
        }
        None
    }

    #[inline]
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let idx = self.find_slot(key)?;
        self.slots[idx].as_ref().map(|(_, v)| v)
    }

    #[inline]
    pub fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let idx = self.find_slot(key)?;
        self.slots[idx].as_mut().map(|(_, v)| v)
    }

    #[inline]
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.find_slot(key).is_some()
    }

    fn grow(&mut self, min_slots: usize) {
        let mut grown = Self::with_total_slots(min_slots, self.max_load, self.seed);
        for slot in self.slots.drain(..) {
            if let Some((k, v)) = slot {
                grown.insert_unique(k, v);
            }
        }
        *self = grown;
    }

    pub fn insert(&mut self, key: K, val: V) -> Option<V> {
        if let Some(idx) = self.find_slot(&key) {
            let slot = self.slots[idx].as_mut().expect("occupied slot");
            return Some(std::mem::replace(&mut slot.1, val));
        }
        self.insert_unique(key, val);
        None
    }

    pub fn insert_unique(&mut self, key: K, val: V) {
        if self.slots.is_empty() {
            *self = Self::with_total_slots(128, self.max_load, self.seed);
        } else if ((self.len + 1) as f64 / self.slots.len() as f64) > self.max_load {
            self.grow(self.slots.len() * 2);
        }
        let h = hash_key(&key, self.seed);
        let tag = tag_of(h);

        // 1. Primary funnel levels: 1 bucket per level.
        for lvl in &mut self.levels {
            let b = fast_mod(mix64(h ^ lvl.salt), lvl.n_buckets);
            let base = lvl.offset + b * FUNNEL_BETA;
            let mask = swar_match_byte(u64::from_le_bytes(self.tags[base..base + FUNNEL_BETA].try_into().unwrap()), 0);
            if mask != 0 {
                let idx = base + ((mask.trailing_zeros() as usize) >> 3);
                self.tags[idx] = tag;
                self.slots[idx] = Some((key, val));
                lvl.used += 1;
                self.len += 1;
                return;
            }
        }

        // 2. Special overflow: two-choice 8-slot buckets (power of two choices).
        let b0 = self.special_buckets_off + fast_mod(mix64(h ^ LEVEL_SALTS[29]), self.special_n_buckets) * FUNNEL_BETA;
        let b1 = self.special_buckets_off + fast_mod(mix64(h ^ LEVEL_SALTS[30]), self.special_n_buckets) * FUNNEL_BETA;
        let chosen = if self.bucket_occupancy(b0) <= self.bucket_occupancy(b1) { b0 } else { b1 };
        if let Some(idx) = self
            .first_empty_in_bucket(chosen)
            .or_else(|| self.first_empty_in_bucket(if chosen == b0 { b1 } else { b0 }))
        {
            self.tags[idx] = tag;
            self.slots[idx] = Some((key, val));
            self.special_used += 1;
            self.len += 1;
            return;
        }

        // 3. Special overflow: uniform double-hash probe backup.
        let lh = mix64(h ^ LEVEL_SALTS[31]);
        let mut pos = (lh as usize) & self.special_probe_mask;
        let h2 = ((((lh >> 32) as usize) | 1) & self.special_probe_mask).max(1);
        for step in 0..self.special_probe_cap {
            let idx = self.special_probe_off + pos;
            if self.tags[idx] == 0 {
                self.tags[idx] = tag;
                self.slots[idx] = Some((key, val));
                self.special_used += 1;
                if step + 1 > self.special_probe_max {
                    self.special_probe_max = step + 1;
                }
                self.len += 1;
                return;
            }
            pos = pos.wrapping_add(h2) & self.special_probe_mask;
        }

        // Extremely rare: `A_special` saturated before global max_load — grow and retry cleanly.
        let new_min = self.slots.len() * 2;
        self.grow(new_min);
        self.insert_unique(key, val);
    }

    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.slots.iter().filter_map(|s| s.as_ref().map(|(k, v)| (k, v)))
    }

    /// Computes exact cache-line (bucket/probe) statistics across every stored key.
    pub fn probe_stats(&self) -> ProbeStats {
        let mut total_hit = 0usize;
        let mut max_hit = 0usize;
        for (k, _) in self.iter() {
            let p = self.count_hit_probes(k);
            total_hit += p;
            max_hit = max_hit.max(p);
        }
        let max_miss = self.levels.iter().filter(|l| l.used > 0).count()
            + if self.special_used > 0 { 2 + self.special_probe_max } else { 0 };
        ProbeStats {
            len: self.len,
            total_slots: self.slots.len(),
            load_factor: self.load_factor(),
            num_levels: self.levels.len(),
            avg_hit_probes: if self.len == 0 { 0.0 } else { total_hit as f64 / self.len as f64 },
            max_hit_probes: max_hit,
            max_miss_probes: max_miss,
        }
    }

    fn count_hit_probes(&self, key: &K) -> usize {
        let h = hash_key(key, self.seed);
        let tag = tag_of(h);
        let mut probes = 0usize;
        for lvl in &self.levels {
            if lvl.used == 0 {
                continue;
            }
            probes += 1;
            let b = fast_mod(mix64(h ^ lvl.salt), lvl.n_buckets);
            if self.search_bucket(lvl.offset + b * FUNNEL_BETA, tag, key).is_some() {
                return probes;
            }
        }
        if self.special_used > 0 {
            let b0 = fast_mod(mix64(h ^ LEVEL_SALTS[29]), self.special_n_buckets);
            probes += 1;
            if self.search_bucket(self.special_buckets_off + b0 * FUNNEL_BETA, tag, key).is_some() {
                return probes;
            }
            let b1 = fast_mod(mix64(h ^ LEVEL_SALTS[30]), self.special_n_buckets);
            if b1 != b0 {
                probes += 1;
                if self.search_bucket(self.special_buckets_off + b1 * FUNNEL_BETA, tag, key).is_some() {
                    return probes;
                }
            }
            let lh = mix64(h ^ LEVEL_SALTS[31]);
            let mut pos = (lh as usize) & self.special_probe_mask;
            let h2 = ((((lh >> 32) as usize) | 1) & self.special_probe_mask).max(1);
            for _ in 0..self.special_probe_max {
                probes += 1;
                let idx = self.special_probe_off + pos;
                if self.tags[idx] == tag
                    && let Some((k, _)) = &self.slots[idx]
                    && k == key
                {
                    return probes;
                }
                pos = pos.wrapping_add(h2) & self.special_probe_mask;
            }
        }
        probes
    }

    /// Builds a dense [`FunnelMap`] from a known-unique exact-size iterator without duplicate-key probes.
    pub fn from_unique_iter_dense<I>(iter: I, max_load_factor: f64) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        I::IntoIter: ExactSizeIterator,
    {
        let it = iter.into_iter();
        let mut map = Self::with_capacity_and_load(it.len(), max_load_factor);
        for (k, v) in it {
            map.insert_unique(k, v);
        }
        map
    }
}

impl<K: Eq + Hash, V: PartialEq> PartialEq for FunnelMap<K, V> {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len && self.iter().all(|(k, v)| other.get(k) == Some(v))
    }
}

impl<K: Eq + Hash, V: Eq> Eq for FunnelMap<K, V> {}

impl<K: Eq + Hash, V> FromIterator<(K, V)> for FunnelMap<K, V> {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(iter: I) -> Self {
        Self::from_iter_dense(iter, DEFAULT_LOAD_FACTOR)
    }
}

impl<K: Eq + Hash, V> Extend<(K, V)> for FunnelMap<K, V> {
    fn extend<I: IntoIterator<Item = (K, V)>>(&mut self, iter: I) {
        for (k, v) in iter {
            self.insert(k, v);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Relocatable Zero-Copy CRC32C-Verified `MmapElasticTable<'a>` (`u64 -> u64`)
// ---------------------------------------------------------------------------

pub const MMAP_ELASTIC_MAGIC: [u8; 8] = *b"CCELAST1";
pub const MMAP_ELASTIC_VERSION: u32 = 1;
const MMAP_HDR_BYTES: usize = 48;
const MMAP_DESC_BYTES: usize = 16;
const MMAP_SLOT_BYTES: usize = 16;
const MMAP_MAX_LEVELS: usize = 32;

#[derive(Clone, Copy, Debug)]
struct MmapLevelDesc {
    offset: usize,
    n_groups: usize,
    max_probe: usize,
    salt: u64,
}

/// Relocatable, zero-copy, CRC32C-verified elastic hash table mapping `u64 -> u64` directly over
/// an immutable byte slice (`mmap`, `SharedBytes`, or `Vec<u8>`), with **zero heap allocations**
/// on mount or lookup and **95%–98% slot density**.
#[derive(Clone, Debug)]
pub struct MmapElasticTable<'a> {
    raw: &'a [u8],
    tags: &'a [u8],
    slots_bytes: &'a [u8],
    levels: [MmapLevelDesc; MMAP_MAX_LEVELS],
    n_levels: usize,
    n_entries: usize,
    total_slots: usize,
    seed: u64,
    crc: u32,
}

impl<'a> MmapElasticTable<'a> {
    /// Builds a relocatable, CRC32C-verified binary [`MmapElasticTable`] image from `(key, value)`
    /// pairs at `max_load_factor` (clamped to `0.50..=0.99`, e.g. `0.95` or `0.97`). Duplicate
    /// keys follow last-write-wins semantics.
    pub fn build(entries: &[(u64, u64)], max_load_factor: f64) -> Vec<u8> {
        let max_load = max_load_factor.clamp(MIN_LOAD_FACTOR, MAX_LOAD_FACTOR);
        let seed_u32 = 0x4343_4531u32;
        let seed = mix64(seed_u32 as u64);
        let min_slots = if entries.is_empty() { 0 } else { ((entries.len() as f64) / max_load).ceil() as usize };
        let (mut levels, total_slots) =
            if min_slots == 0 { (Vec::new(), 0) } else { plan_elastic_levels(min_slots, seed) };
        let mut tags = vec![0u8; total_slots];
        let mut slots = vec![[0u64; 2]; total_slots];
        let mut live = 0usize;
        let mut frontier = 0usize;
        let delta = (1.0 - max_load).max(0.01);

        for &(k, v) in entries {
            let h = hash_u64_key(k, seed);
            let tag = tag_of(h);
            // Update in place if duplicate key already exists.
            let mut updated = false;
            for lvl in &levels {
                if lvl.max_probe == 0 {
                    continue;
                }
                let mut g = level_group_start(h, lvl.salt, lvl.n_groups);
                for _ in 0..lvl.max_probe {
                    let base = lvl.offset + g * ELASTIC_GROUP;
                    let word = u64::from_le_bytes(tags[base..base + ELASTIC_GROUP].try_into().unwrap());
                    let mut mask = swar_match_byte(word, tag);
                    while mask != 0 {
                        let lane = (mask.trailing_zeros() as usize) >> 3;
                        let idx = base + lane;
                        if slots[idx][0] == k {
                            slots[idx][1] = v;
                            updated = true;
                            break;
                        }
                        mask &= mask - 1;
                    }
                    if updated {
                        break;
                    }
                    g = next_group(g, lvl.n_groups);
                }
                if updated {
                    break;
                }
            }
            if updated {
                continue;
            }
            let n_levels = levels.len();
            while frontier + 1 < n_levels {
                let lvl = &levels[frontier];
                let eps = (lvl.cap - lvl.occupied) as f64 / lvl.cap as f64;
                if eps <= delta * 0.5 || lvl.occupied >= lvl.cap {
                    frontier += 1;
                } else {
                    break;
                }
            }

            let place = |levels: &mut [ElasticLevel],
                         tags: &mut [u8],
                         slots: &mut [[u64; 2]],
                         li: usize,
                         budget: usize|
             -> bool {
                let lvl = &mut levels[li];
                if lvl.occupied >= lvl.cap {
                    return false;
                }
                let mut g = level_group_start(h, lvl.salt, lvl.n_groups);
                for step in 0..budget.min(lvl.n_groups) {
                    let base = lvl.offset + g * ELASTIC_GROUP;
                    let word = u64::from_le_bytes(tags[base..base + ELASTIC_GROUP].try_into().unwrap());
                    let empty = swar_match_byte(word, 0);
                    if empty != 0 {
                        let lane = (empty.trailing_zeros() as usize) >> 3;
                        let idx = base + lane;
                        tags[idx] = tag;
                        slots[idx] = [k, v];
                        lvl.occupied += 1;
                        if step + 1 > lvl.max_probe {
                            lvl.max_probe = step + 1;
                        }
                        return true;
                    }
                    g = next_group(g, lvl.n_groups);
                }
                false
            };

            let i = frontier;
            let mut placed = false;
            let log_inv_delta = (1.0 / delta).log2().max(1.0);
            let tail_cap = (log_inv_delta * 0.75).ceil().max(3.0) as usize;
            if i + 1 < n_levels {
                let cap_i = levels[i].cap;
                let cap_next = levels[i + 1].cap;
                let ng_i = levels[i].n_groups;
                let ng_next = levels[i + 1].n_groups;
                let eps_i = (cap_i - levels[i].occupied) as f64 / cap_i as f64;
                let eps_next = (cap_next - levels[i + 1].occupied) as f64 / cap_next as f64;
                if eps_i > delta * 0.5 && eps_next > 0.25 {
                    let log_inv_eps = (1.0 / eps_i).log2().max(0.5);
                    let budget = (0.6 * log_inv_eps.min(log_inv_delta)).ceil().max(1.0) as usize;
                    placed = place(&mut levels, &mut tags, &mut slots, i, budget)
                        || place(&mut levels, &mut tags, &mut slots, i + 1, tail_cap.min(ng_next));
                } else {
                    placed = place(&mut levels, &mut tags, &mut slots, i, tail_cap.min(ng_i));
                }
            }
            if !placed {
                'fallback: for round_budget in [tail_cap, tail_cap * 2, usize::MAX] {
                    for li in (i..n_levels).chain(0..i) {
                        let lim = round_budget.min(levels[li].n_groups);
                        if place(&mut levels, &mut tags, &mut slots, li, lim) {
                            placed = true;
                            break 'fallback;
                        }
                    }
                }
            }
            assert!(placed, "MmapElasticTable::build ran out of slots");
            live += 1;
        }

        let tags_padded = total_slots.div_ceil(8) * 8;
        let desc_bytes = levels.len() * MMAP_DESC_BYTES;
        let total_bytes = MMAP_HDR_BYTES + desc_bytes + tags_padded + total_slots * MMAP_SLOT_BYTES;
        let mut out = vec![0u8; total_bytes];

        out[0..8].copy_from_slice(&MMAP_ELASTIC_MAGIC);
        out[8..12].copy_from_slice(&MMAP_ELASTIC_VERSION.to_le_bytes());
        out[12..16].copy_from_slice(&0u32.to_le_bytes());
        out[16..24].copy_from_slice(&(live as u64).to_le_bytes());
        out[24..32].copy_from_slice(&(total_slots as u64).to_le_bytes());
        out[32..36].copy_from_slice(&(levels.len() as u32).to_le_bytes());
        out[36..40].copy_from_slice(&seed_u32.to_le_bytes());

        let mut off = MMAP_HDR_BYTES;
        for lvl in &levels {
            out[off..off + 4].copy_from_slice(&(lvl.offset as u32).to_le_bytes());
            out[off + 4..off + 8].copy_from_slice(&(lvl.n_groups as u32).to_le_bytes());
            out[off + 8..off + 12].copy_from_slice(&(lvl.max_probe as u32).to_le_bytes());
            out[off + 12..off + 16].copy_from_slice(&(lvl.occupied as u32).to_le_bytes());
            off += MMAP_DESC_BYTES;
        }
        out[off..off + total_slots].copy_from_slice(&tags);
        off += tags_padded;
        for &[k, v] in &slots {
            out[off..off + 8].copy_from_slice(&k.to_le_bytes());
            out[off + 8..off + 16].copy_from_slice(&v.to_le_bytes());
            off += MMAP_SLOT_BYTES;
        }
        debug_assert_eq!(off, total_bytes);

        // CRC32C covers header `[0..40]` plus all payload bytes `[48..total_bytes]`.
        let c = crc32c_update(!0u32, &out[0..40]);
        let crc = !crc32c_update(c, &out[MMAP_HDR_BYTES..]);
        out[40..44].copy_from_slice(&crc.to_le_bytes());
        out
    }

    /// Convenience builder encoding `(offset: u32, len: u32)` values into packed `u64` entries.
    pub fn build_pairs(entries: &[(u64, (u32, u32))], max_load_factor: f64) -> Vec<u8> {
        let packed: Vec<(u64, u64)> = entries.iter().map(|&(k, (a, b))| (k, (a as u64) | ((b as u64) << 32))).collect();
        Self::build(&packed, max_load_factor)
    }

    /// Mounts a [`MmapElasticTable`] zero-copy from `bytes` and verifies its CRC32C checksum.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, String> {
        let tbl = Self::parse_header(bytes)?;
        let c = crc32c_update(!0u32, &bytes[0..40]);
        let actual = !crc32c_update(c, &bytes[MMAP_HDR_BYTES..]);
        if actual != tbl.crc {
            return Err(format!("MmapElasticTable CRC32C mismatch: expected {:#010x}, got {:#010x}", tbl.crc, actual));
        }
        Ok(tbl)
    }

    /// Mounts a [`MmapElasticTable`] zero-copy without recomputing payload CRC32C (use only when
    /// an outer container already verified integrity). Still validates all header & level bounds.
    pub fn from_bytes_unchecked(bytes: &'a [u8]) -> Result<Self, String> {
        Self::parse_header(bytes)
    }

    fn parse_header(bytes: &'a [u8]) -> Result<Self, String> {
        if bytes.len() < MMAP_HDR_BYTES {
            return Err("MmapElasticTable truncated header".into());
        }
        if bytes[0..8] != MMAP_ELASTIC_MAGIC {
            return Err("MmapElasticTable invalid magic".into());
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != MMAP_ELASTIC_VERSION {
            return Err(format!("MmapElasticTable unsupported version {version}"));
        }
        let n_entries = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;
        let total_slots = u64::from_le_bytes(bytes[24..32].try_into().unwrap()) as usize;
        let n_levels = u32::from_le_bytes(bytes[32..36].try_into().unwrap()) as usize;
        let seed_u32 = u32::from_le_bytes(bytes[36..40].try_into().unwrap());
        let crc = u32::from_le_bytes(bytes[40..44].try_into().unwrap());
        if n_levels > MMAP_MAX_LEVELS {
            return Err(format!("MmapElasticTable invalid level count {n_levels}"));
        }
        let desc_bytes = n_levels * MMAP_DESC_BYTES;
        let tags_padded = total_slots.checked_add(7).ok_or("MmapElasticTable size overflow")? & !7;
        let slots_len = total_slots.checked_mul(MMAP_SLOT_BYTES).ok_or("MmapElasticTable size overflow")?;
        let expected = MMAP_HDR_BYTES
            .checked_add(desc_bytes)
            .and_then(|x| x.checked_add(tags_padded))
            .and_then(|x| x.checked_add(slots_len))
            .ok_or("MmapElasticTable size overflow")?;
        if bytes.len() < expected {
            return Err(format!("MmapElasticTable truncated: need {expected} bytes, have {}", bytes.len()));
        }

        let seed = mix64(seed_u32 as u64);
        let mut levels = [MmapLevelDesc { offset: 0, n_groups: 0, max_probe: 0, salt: 0 }; MMAP_MAX_LEVELS];
        let mut off = MMAP_HDR_BYTES;
        for (i, slot) in levels.iter_mut().take(n_levels).enumerate() {
            let loff = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as usize;
            let n_groups = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()) as usize;
            let max_probe = u32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap()) as usize;
            let cap = n_groups.checked_mul(ELASTIC_GROUP).ok_or("MmapElasticTable level cap overflow")?;
            if n_groups == 0
                || !loff.is_multiple_of(ELASTIC_GROUP)
                || loff.checked_add(cap).is_none_or(|end| end > total_slots)
                || max_probe > n_groups
            {
                return Err(format!("MmapElasticTable corrupt level descriptor {i}"));
            }
            *slot = MmapLevelDesc {
                offset: loff,
                n_groups,
                max_probe,
                salt: mix64(LEVEL_SALTS[i % LEVEL_SALTS.len()] ^ seed),
            };
            off += MMAP_DESC_BYTES;
        }
        let tags = &bytes[off..off + total_slots];
        let slots_off = off + tags_padded;
        let slots_bytes = &bytes[slots_off..slots_off + slots_len];

        Ok(Self { raw: &bytes[..expected], tags, slots_bytes, levels, n_levels, n_entries, total_slots, seed, crc })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.n_entries
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n_entries == 0
    }

    #[inline]
    pub fn total_slots(&self) -> usize {
        self.total_slots
    }

    #[inline]
    pub fn load_factor(&self) -> f64 {
        if self.total_slots == 0 { 0.0 } else { self.n_entries as f64 / self.total_slots as f64 }
    }

    #[inline]
    pub fn num_levels(&self) -> usize {
        self.n_levels
    }

    #[inline]
    pub fn crc32c(&self) -> u32 {
        self.crc
    }

    #[inline]
    pub fn as_bytes(&self) -> &'a [u8] {
        self.raw
    }

    #[inline(always)]
    fn read_slot(&self, idx: usize) -> (u64, u64) {
        let base = idx * MMAP_SLOT_BYTES;
        let k = u64::from_le_bytes(self.slots_bytes[base..base + 8].try_into().unwrap());
        let v = u64::from_le_bytes(self.slots_bytes[base + 8..base + 16].try_into().unwrap());
        (k, v)
    }

    /// Zero-allocation `O(1)` lookup directly from the underlying byte slice via two-pass
    /// 8-way SWAR grouped elastic probing.
    #[inline]
    pub fn get(&self, key: u64) -> Option<u64> {
        if self.n_entries == 0 {
            return None;
        }
        let h = hash_u64_key(key, self.seed);
        let tag = tag_of(h);
        for lvl in &self.levels[..self.n_levels] {
            if lvl.max_probe == 0 {
                continue;
            }
            let g = level_group_start(h, lvl.salt, lvl.n_groups);
            let base = lvl.offset + g * ELASTIC_GROUP;
            let word = u64::from_le_bytes(self.tags[base..base + ELASTIC_GROUP].try_into().unwrap());
            let mut mask = swar_match_byte(word, tag);
            while mask != 0 {
                let lane = (mask.trailing_zeros() as usize) >> 3;
                let (k, v) = self.read_slot(base + lane);
                if k == key {
                    return Some(v);
                }
                mask &= mask - 1;
            }
        }
        for lvl in &self.levels[..self.n_levels] {
            if lvl.max_probe <= 1 {
                continue;
            }
            let mut g = next_group(level_group_start(h, lvl.salt, lvl.n_groups), lvl.n_groups);
            for _ in 1..lvl.max_probe {
                let base = lvl.offset + g * ELASTIC_GROUP;
                let word = u64::from_le_bytes(self.tags[base..base + ELASTIC_GROUP].try_into().unwrap());
                let mut mask = swar_match_byte(word, tag);
                while mask != 0 {
                    let lane = (mask.trailing_zeros() as usize) >> 3;
                    let (k, v) = self.read_slot(base + lane);
                    if k == key {
                        return Some(v);
                    }
                    mask &= mask - 1;
                }
                g = next_group(g, lvl.n_groups);
            }
        }
        None
    }

    /// Zero-allocation lookup unpacking a `(u32, u32)` pair (e.g. `(offset, len)`).
    #[inline]
    pub fn get_pair(&self, key: u64) -> Option<(u32, u32)> {
        self.get(key).map(|v| (v as u32, (v >> 32) as u32))
    }

    #[inline]
    pub fn contains_key(&self, key: u64) -> bool {
        self.get(key).is_some()
    }

    pub fn iter(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.tags.iter().enumerate().filter_map(|(i, &t)| (t != 0).then(|| self.read_slot(i)))
    }

    pub fn probe_stats(&self) -> ProbeStats {
        let mut total_hit = 0usize;
        let mut max_hit = 0usize;
        for (k, _) in self.iter() {
            let h = hash_u64_key(k, self.seed);
            let tag = tag_of(h);
            let mut probes = 0usize;
            let mut found = false;
            'pass1: for lvl in &self.levels[..self.n_levels] {
                if lvl.max_probe == 0 {
                    continue;
                }
                probes += 1;
                let g = level_group_start(h, lvl.salt, lvl.n_groups);
                let base = lvl.offset + g * ELASTIC_GROUP;
                let word = u64::from_le_bytes(self.tags[base..base + ELASTIC_GROUP].try_into().unwrap());
                let mut mask = swar_match_byte(word, tag);
                while mask != 0 {
                    let lane = (mask.trailing_zeros() as usize) >> 3;
                    if self.read_slot(base + lane).0 == k {
                        found = true;
                        break 'pass1;
                    }
                    mask &= mask - 1;
                }
            }
            if !found {
                'pass2: for lvl in &self.levels[..self.n_levels] {
                    if lvl.max_probe <= 1 {
                        continue;
                    }
                    let mut g = next_group(level_group_start(h, lvl.salt, lvl.n_groups), lvl.n_groups);
                    for _ in 1..lvl.max_probe {
                        probes += 1;
                        let base = lvl.offset + g * ELASTIC_GROUP;
                        let word = u64::from_le_bytes(self.tags[base..base + ELASTIC_GROUP].try_into().unwrap());
                        let mut mask = swar_match_byte(word, tag);
                        while mask != 0 {
                            let lane = (mask.trailing_zeros() as usize) >> 3;
                            if self.read_slot(base + lane).0 == k {
                                break 'pass2;
                            }
                            mask &= mask - 1;
                        }
                        g = next_group(g, lvl.n_groups);
                    }
                }
            }
            total_hit += probes;
            max_hit = max_hit.max(probes);
        }
        let max_miss: usize = self.levels[..self.n_levels].iter().map(|l| l.max_probe).sum();
        ProbeStats {
            len: self.n_entries,
            total_slots: self.total_slots,
            load_factor: self.load_factor(),
            num_levels: self.n_levels,
            avg_hit_probes: if self.n_entries == 0 { 0.0 } else { total_hit as f64 / self.n_entries as f64 },
            max_hit_probes: max_hit,
            max_miss_probes: max_miss,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for b in bytes {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }

    #[test]
    fn crc32c_hw_matches_sw_and_standard_vector() {
        // RFC 3720 / iSCSI standard CRC32C check value for "123456789".
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        for len in 0..=131usize {
            let data: Vec<u8> = (0..len).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
            let sw = !crc32c_sw(!0u32, &data);
            let hw = crc32c(&data);
            assert_eq!(hw, sw, "crc32c mismatch at len={len}");
        }
    }

    #[test]
    fn blake3_matches_official_test_vectors() {
        // Official BLAKE3-256 test vectors (BLAKE3-team/BLAKE3 test_vectors.json).
        let seq = |n: usize| -> Vec<u8> { (0..n).map(|i| (i % 251) as u8).collect() };
        assert_eq!(hex(&blake3_hash(&seq(0))), "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262");
        assert_eq!(hex(&blake3_hash(&seq(3))), "e1be4d7a8ab5560aa4199eea339849ba8e293d55ca0a81006726d184519e647f");
        assert_eq!(hex(&blake3_hash(&seq(1024))), "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7");
        assert_eq!(hex(&blake3_hash(&seq(1025))), "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444");
        assert_eq!(hex(&blake3_hash(&seq(2048))), "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a");
        // Streaming update in odd chunk sizes must match single-shot hash bit-for-bit.
        let big = seq(10_240);
        let single = blake3_hash(&big);
        let mut h = Blake3Hasher::new();
        for chunk in big.chunks(73) {
            h.update(chunk);
        }
        assert_eq!(h.finalize(), single);
    }

    #[test]
    fn elastic_map_95_and_98_percent_density_o1_avg_and_bounded_max() {
        for (n, target_load, max_avg, max_worst) in
            [(20_000usize, 0.95, 3.0, 48usize), (20_000usize, 0.98, 4.5, 96usize)]
        {
            let mut map = ElasticMap::with_capacity_and_load(n, target_load);
            for i in 0..n as u64 {
                assert_eq!(map.insert(i.wrapping_mul(0x9E37_79B9) ^ 0x55AA_1234, i * 3 + 7), None);
            }
            assert_eq!(map.len(), n);
            let st = map.probe_stats();
            assert!(
                st.load_factor >= target_load - 0.015,
                "expected load >= {:.3}, got {:.4}",
                target_load - 0.015,
                st.load_factor
            );
            assert!(
                st.avg_hit_probes <= max_avg,
                "load {:.3}: avg_hit_probes {:.2} > {max_avg}",
                st.load_factor,
                st.avg_hit_probes
            );
            assert!(
                st.max_hit_probes <= max_worst,
                "load {:.3}: max_hit_probes {} > {max_worst}",
                st.load_factor,
                st.max_hit_probes
            );
            // Verify 100% positive hits, update semantics, and 100% negative misses.
            for i in 0..n as u64 {
                let k = i.wrapping_mul(0x9E37_79B9) ^ 0x55AA_1234;
                assert_eq!(map.get(&k), Some(&(i * 3 + 7)));
            }
            for i in n as u64..(n as u64 + 5_000) {
                let k = i.wrapping_mul(0x9E37_79B9) ^ 0x55AA_1234;
                assert_eq!(map.get(&k), None);
            }
            // Overwrite existing key preserves len and updates value.
            let k0 = 0x55AA_1234u64;
            assert_eq!(map.insert(k0, 999_999), Some(7));
            assert_eq!(map.len(), n);
            assert_eq!(map.get(&k0), Some(&999_999));
        }
    }

    #[test]
    fn elastic_map_dynamic_growth_preserves_all_entries() {
        let mut map = ElasticMap::new();
        for i in 0..5_000u64 {
            assert_eq!(map.insert(format!("sym_{i}"), i as u32), None);
        }
        assert_eq!(map.len(), 5_000);
        for i in 0..5_000u64 {
            assert_eq!(map.get(format!("sym_{i}").as_str()), Some(&(i as u32)));
        }
        assert_eq!(map.get("nonexistent_sym"), None);
    }

    #[test]
    fn funnel_map_95_and_97_percent_density_bounded_cache_line_probes() {
        for (n, target_load, max_avg, max_worst) in
            [(20_000usize, 0.95, 2.0, 28usize), (20_000usize, 0.97, 2.5, 48usize)]
        {
            let mut map = FunnelMap::with_capacity_and_load(n, target_load);
            for i in 0..n as u64 {
                assert_eq!(map.insert(i.wrapping_mul(0xD6E8_FEB8) ^ 0xCAFE_BABE, i ^ 0x1234_5678), None);
            }
            assert_eq!(map.len(), n);
            let st = map.probe_stats();
            assert!(
                st.load_factor >= target_load - 0.03,
                "funnel load {:.4} below {:.3}",
                st.load_factor,
                target_load - 0.03
            );
            assert!(
                st.avg_hit_probes <= max_avg,
                "funnel load {:.3}: avg_hit_probes {:.2} > {max_avg}",
                st.load_factor,
                st.avg_hit_probes
            );
            assert!(
                st.max_hit_probes <= max_worst,
                "funnel load {:.3}: max_hit_probes {} > {max_worst}",
                st.load_factor,
                st.max_hit_probes
            );
            for i in 0..n as u64 {
                let k = i.wrapping_mul(0xD6E8_FEB8) ^ 0xCAFE_BABE;
                assert_eq!(map.get(&k), Some(&(i ^ 0x1234_5678)));
            }
            for i in n as u64..(n as u64 + 5_000) {
                let k = i.wrapping_mul(0xD6E8_FEB8) ^ 0xCAFE_BABE;
                assert_eq!(map.get(&k), None);
            }
        }
    }

    #[test]
    fn mmap_elastic_table_roundtrip_unaligned_and_corruption_detection() {
        let entries: Vec<(u64, u64)> =
            (0..15_000u64).map(|i| (mix64(i + 1), (i << 32) | (i.wrapping_mul(17) & 0xFFFF_FFFF))).collect();
        let bytes = MmapElasticTable::build(&entries, 0.96);

        // 1. Mount directly (verified CRC32C) and check every entry + misses + probe stats.
        let tbl = MmapElasticTable::from_bytes(&bytes).expect("valid MmapElasticTable");
        assert_eq!(tbl.len(), entries.len());
        assert!(tbl.load_factor() >= 0.94, "expected >= 94% density, got {:.4}", tbl.load_factor());
        let st = tbl.probe_stats();
        assert!(st.avg_hit_probes <= 3.5, "avg_hit_probes {:.2}", st.avg_hit_probes);
        for &(k, v) in &entries {
            assert_eq!(tbl.get(k), Some(v));
            assert_eq!(tbl.get_pair(k), Some((v as u32, (v >> 32) as u32)));
        }
        for i in 15_000..20_000u64 {
            assert_eq!(tbl.get(mix64(i + 1)), None);
        }

        // 2. Relocatability at an arbitrary unaligned byte offset inside a larger buffer.
        let mut padded = vec![0xAAu8; 3];
        padded.extend_from_slice(&bytes);
        let reloc = MmapElasticTable::from_bytes(&padded[3..]).expect("unaligned relocatable mount");
        assert_eq!(reloc.get(entries[0].0), Some(entries[0].1));
        assert_eq!(reloc.get(entries[14_999].0), Some(entries[14_999].1));

        // 3. Bit-flip corruption detection via CRC32C.
        let mut corrupt = bytes.clone();
        let mid = corrupt.len() / 2;
        corrupt[mid] ^= 0x01;
        assert!(MmapElasticTable::from_bytes(&corrupt).is_err(), "CRC32C must reject corrupted bytes");

        // 4. Empty table roundtrip.
        let empty_bytes = MmapElasticTable::build(&[], 0.95);
        let empty = MmapElasticTable::from_bytes(&empty_bytes).expect("empty table valid");
        assert!(empty.is_empty());
        assert_eq!(empty.get(42), None);
    }

    #[test]
    fn blake3_parallel_matches_scalar_across_boundaries() {
        let big_len = 512 * 1024 + 137;
        let data: Vec<u8> = (0..big_len).map(|i: usize| ((i.wrapping_mul(131) ^ (i >> 5)) & 0xFF) as u8).collect();
        for &len in &[0usize, 1, 63, 64, 1023, 1024, 1025, 65_535, 65_536, 65_537, 131_072, 262_144, big_len] {
            assert_eq!(
                blake3_hash_parallel(&data[..len]),
                blake3_hash(&data[..len]),
                "mismatch at len={len}"
            );
        }
        // Unaligned prefix + parallel bulk payload + trailer (mirrors `.ccw` streaming layout).
        for &prefix in &[0usize, 17, 128, 1023, 1024, 1025, 2500] {
            for &tail in &[0usize, 8, 32, 1024] {
                let mid = 200 * 1024 + 19;
                let mut h_seq = Blake3Hasher::new();
                h_seq.update(&data[..prefix]);
                h_seq.update(&data[prefix..prefix + mid]);
                h_seq.update(&data[prefix + mid..prefix + mid + tail]);

                let mut h_par = Blake3Hasher::new();
                h_par.update(&data[..prefix]);
                h_par.update_parallel(&data[prefix..prefix + mid]);
                h_par.update(&data[prefix + mid..prefix + mid + tail]);

                assert_eq!(h_par.finalize(), h_seq.finalize(), "prefix={prefix} tail={tail}");
            }
        }
    }
}
