//! Zero-dependency, parallel-section, bulk-LE deterministic binary codec for [`super::CheckedPack`].
//!
//! Layout (`PACK_VERSION = 2`):
//! - Magic (`b"CCKP\x00\x01"`, 6 bytes) + schema version (`u32`, 4 bytes)
//! - Header: target triple, `prefix_defs`, `next_closure_def`, crate stamps
//! - 4-section byte-length table `[tcx_len, world_len, facts_len, entries_len]` (`4 * u32`)
//! - Section 0: `Tcx` flat interner tables (`ents: [[u32; 4]]`, `pool: [u32]`)
//! - Section 1: `World` solver tables (all 25 public fields, maps sorted by key for byte-exact determinism)
//! - Section 2: `Facts` checker tables (all 35 fields including `DefPaths` raw parts with `LISTED_BIT` intact)
//! - Section 3: `CheckedEntry` vector (`def`, `Verdict`, `TypedBody` + flat `Body`)
//! - Trailing 64-bit integrity checksum over all preceding bytes (4-lane parallel word hash).

use super::{CheckedEntry, CheckedPack, CrateStamp, PACK_MAGIC, PACK_VERSION};
use crate::ast::Body;
use crate::capture_place::PK;
use crate::cx::Adj;
use crate::errors::TypeErr;
use crate::exec::Verdict;
use crate::facts::Facts;
use crate::prep::deleg::Deleg;
use crate::typed::{CapT, ClosT, TypedBody};
use concorde_ty::dump::DefPaths;
use concorde_ty::solve_cpu::goal::Clause;
use concorde_ty::solve_cpu::tcx::FxMap;
use concorde_ty::solve_cpu::world::{DefInfo, ImplRec, LangDefs, Pred};
use concorde_ty::solve_cpu::{Tcx, World};
use std::sync::OnceLock;

const K0: u64 = 0x517c_c1b7_2722_0a95;
const K1: u64 = 0x9e37_79b9_7f4a_7c15;
const K2: u64 = 0xbf58_476d_1ce4_e5b9;
const K3: u64 = 0x94d0_49bb_1331_11eb;

/// Fast 4-lane 64-bit chunk hash (~25 GB/s per core on Apple Silicon).
#[inline]
fn hash_chunk(bytes: &[u8], seed: u64) -> u64 {
    let mut h0 = 0xcbf2_9ce4_8422_2325u64 ^ seed;
    let mut h1 = 0x8422_2325_cbf2_9ce4u64 ^ seed.wrapping_mul(K1);
    let mut h2 = 0x9e37_79b9_7f4a_7c15u64 ^ (bytes.len() as u64);
    let mut h3 = 0x517c_c1b7_2722_0a95u64 ^ seed.rotate_left(17);

    let mut chunks = bytes.chunks_exact(32);
    for c in chunks.by_ref() {
        let w0 = u64::from_le_bytes(c[0..8].try_into().unwrap());
        let w1 = u64::from_le_bytes(c[8..16].try_into().unwrap());
        let w2 = u64::from_le_bytes(c[16..24].try_into().unwrap());
        let w3 = u64::from_le_bytes(c[24..32].try_into().unwrap());
        h0 = (h0 ^ w0).wrapping_mul(K0);
        h1 = (h1 ^ w1).wrapping_mul(K1);
        h2 = (h2 ^ w2).wrapping_mul(K2);
        h3 = (h3 ^ w3).wrapping_mul(K3);
    }
    let rem = chunks.remainder();
    let mut rem8 = rem.chunks_exact(8);
    for c in rem8.by_ref() {
        let w = u64::from_le_bytes(c.try_into().unwrap());
        h0 = (h0.rotate_left(7) ^ w).wrapping_mul(K0);
    }
    let tail = rem8.remainder();
    if !tail.is_empty() {
        let mut w = [0u8; 8];
        w[..tail.len()].copy_from_slice(tail);
        h1 = (h1.rotate_left(11) ^ u64::from_le_bytes(w)).wrapping_mul(K1);
    }
    let mut h = h0 ^ h1.rotate_left(13) ^ h2.rotate_left(29) ^ h3.rotate_left(47);
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h
}

/// Deterministic parallel 64-bit integrity checksum over `bytes` (splits into 4 MiB stripes when large).
fn fast_checksum64(bytes: &[u8]) -> u64 {
    const STRIPE: usize = 4 * 1024 * 1024;
    if bytes.len() < STRIPE * 2 {
        return hash_chunk(bytes, 0);
    }
    let parts: Vec<&[u8]> = bytes.chunks(STRIPE).collect();
    let hashes: Vec<u64> = std::thread::scope(|sc| {
        let mut hs = Vec::with_capacity(parts.len().saturating_sub(1));
        for (i, chunk) in parts[..parts.len() - 1].iter().enumerate() {
            hs.push(sc.spawn(move || hash_chunk(chunk, (i as u64).wrapping_add(1))));
        }
        let last_idx = parts.len() - 1;
        let last = hash_chunk(parts[last_idx], (last_idx as u64).wrapping_add(1));
        let mut out: Vec<u64> = hs.into_iter().map(|h| h.join().unwrap()).collect();
        out.push(last);
        out
    });
    let mut acc = bytes.len() as u64;
    for (i, h) in hashes.into_iter().enumerate() {
        acc = (acc.rotate_left(9) ^ h ^ ((i as u64).wrapping_mul(K1))).wrapping_mul(K0);
    }
    acc ^= acc >> 33;
    acc = acc.wrapping_mul(0xff51_afd7_ed55_8ccd);
    acc ^= acc >> 33;
    acc
}

/// Bulk raw-slice copy helper for POD little-endian integer arrays (0 per-element overhead on LE targets).
#[cfg(target_endian = "little")]
#[inline]
fn extend_pod_le<T: Copy>(dst: &mut Vec<u8>, slice: &[T]) {
    let nbytes = std::mem::size_of_val(slice);
    if nbytes == 0 {
        return;
    }
    // SAFETY: `T` is a plain-old-data integer/array type with no padding bytes; we only read its initialized bytes.
    let raw = unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), nbytes) };
    dst.extend_from_slice(raw);
}

#[cfg(target_endian = "little")]
#[inline]
fn read_pod_le<T: Copy>(raw: &[u8], count: usize) -> Vec<T> {
    let nbytes = count * std::mem::size_of::<T>();
    debug_assert_eq!(raw.len(), nbytes);
    let mut out = Vec::<T>::with_capacity(count);
    if nbytes > 0 {
        // SAFETY: `out` has capacity `count * size_of::<T>()`, `T` is POD with no invalid bit patterns, and we copy
        // `nbytes` initialized bytes from `raw` before setting `len = count`.
        unsafe {
            std::ptr::copy_nonoverlapping(raw.as_ptr(), out.as_mut_ptr().cast::<u8>(), nbytes);
            out.set_len(count);
        }
    }
    out
}

struct Enc {
    buf: Vec<u8>,
}

impl Enc {
    fn new(cap: usize) -> Self {
        Self { buf: Vec::with_capacity(cap) }
    }

    #[inline]
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    #[inline]
    fn bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }

    #[inline]
    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn bytes(&mut self, s: &[u8]) {
        self.u32(s.len() as u32);
        self.buf.extend_from_slice(s);
    }

    fn str(&mut self, s: &str) {
        self.bytes(s.as_bytes());
    }

    fn u16_slice(&mut self, s: &[u16]) {
        self.u32(s.len() as u32);
        #[cfg(target_endian = "little")]
        extend_pod_le(&mut self.buf, s);
        #[cfg(not(target_endian = "little"))]
        {
            self.buf.reserve(s.len() * 2);
            for &v in s {
                self.buf.extend_from_slice(&v.to_le_bytes());
            }
        }
    }

    fn u32_slice(&mut self, s: &[u32]) {
        self.u32(s.len() as u32);
        #[cfg(target_endian = "little")]
        extend_pod_le(&mut self.buf, s);
        #[cfg(not(target_endian = "little"))]
        {
            self.buf.reserve(s.len() * 4);
            for &v in s {
                self.buf.extend_from_slice(&v.to_le_bytes());
            }
        }
    }

    fn u64_slice(&mut self, s: &[u64]) {
        self.u32(s.len() as u32);
        #[cfg(target_endian = "little")]
        extend_pod_le(&mut self.buf, s);
        #[cfg(not(target_endian = "little"))]
        {
            self.buf.reserve(s.len() * 8);
            for &v in s {
                self.buf.extend_from_slice(&v.to_le_bytes());
            }
        }
    }

    fn bool_slice(&mut self, s: &[bool]) {
        self.u32(s.len() as u32);
        self.buf.reserve(s.len());
        for &b in s {
            self.buf.push(u8::from(b));
        }
    }

    fn u32_pair_slice(&mut self, s: &[(u32, u32)]) {
        self.u32(s.len() as u32);
        self.buf.reserve(s.len() * 8);
        for &(a, b) in s {
            self.u32(a);
            self.u32(b);
        }
    }

    fn u32_arr2_slice(&mut self, s: &[[u32; 2]]) {
        self.u32(s.len() as u32);
        #[cfg(target_endian = "little")]
        extend_pod_le(&mut self.buf, s);
        #[cfg(not(target_endian = "little"))]
        {
            self.buf.reserve(s.len() * 8);
            for &[a, b] in s {
                self.u32(a);
                self.u32(b);
            }
        }
    }

    fn u32_arr3_slice(&mut self, s: &[[u32; 3]]) {
        self.u32(s.len() as u32);
        #[cfg(target_endian = "little")]
        extend_pod_le(&mut self.buf, s);
        #[cfg(not(target_endian = "little"))]
        {
            self.buf.reserve(s.len() * 12);
            for &[a, b, c] in s {
                self.u32(a);
                self.u32(b);
                self.u32(c);
            }
        }
    }

    fn map_sorted<K: Copy + Ord, V>(&mut self, m: &FxMap<K, V>, mut write_kv: impl FnMut(&mut Self, K, &V)) {
        let mut entries: Vec<(K, &V)> = m.iter().map(|(&k, v)| (k, v)).collect();
        entries.sort_unstable_by_key(|&(k, _)| k);
        self.u32(entries.len() as u32);
        for (k, v) in entries {
            write_kv(self, k, v);
        }
    }

    fn map_u32_u32(&mut self, m: &FxMap<u32, u32>) {
        self.map_sorted(m, |e, k, &v| {
            e.u32(k);
            e.u32(v);
        });
    }

    fn map_u32_vec_u32(&mut self, m: &FxMap<u32, Vec<u32>>) {
        self.map_sorted(m, |e, k, v| {
            e.u32(k);
            e.u32_slice(v);
        });
    }

    fn map_u32_vec_pair(&mut self, m: &FxMap<u32, Vec<(u32, u32)>>) {
        self.map_sorted(m, |e, k, v| {
            e.u32(k);
            e.u32_pair_slice(v);
        });
    }

    fn map_pair_u32(&mut self, m: &FxMap<(u32, u32), u32>) {
        self.map_sorted(m, |e, (a, b), &v| {
            e.u32(a);
            e.u32(b);
            e.u32(v);
        });
    }

    fn map_pair_vec_pair(&mut self, m: &FxMap<(u32, u32), Vec<(u32, u32)>>) {
        self.map_sorted(m, |e, (a, b), v| {
            e.u32(a);
            e.u32(b);
            e.u32_pair_slice(v);
        });
    }
}

struct Dec<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> Dec<'a> {
    fn new(src: &'a [u8]) -> Self {
        Self { src, pos: 0 }
    }

    #[inline]
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or_else(|| "CheckedPack: length overflow".to_string())?;
        if end > self.src.len() {
            return Err(format!("CheckedPack: unexpected EOF at {} (need {n}, have {})", self.pos, self.src.len()));
        }
        let s = &self.src[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    #[inline]
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    #[inline]
    fn bool(&mut self) -> Result<bool, String> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            x => Err(format!("CheckedPack: invalid bool tag {x}")),
        }
    }

    #[inline]
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    #[inline]
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    #[inline]
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn bytes(&mut self) -> Result<Vec<u8>, String> {
        let n = self.u32()? as usize;
        Ok(self.take(n)?.to_vec())
    }

    fn str(&mut self) -> Result<String, String> {
        let n = self.u32()? as usize;
        let b = self.take(n)?;
        std::str::from_utf8(b).map(str::to_string).map_err(|e| format!("CheckedPack: invalid utf8: {e}"))
    }

    fn u16_vec(&mut self) -> Result<Vec<u16>, String> {
        let n = self.u32()? as usize;
        let raw = self.take(n.checked_mul(2).ok_or("CheckedPack: u16 vec overflow")?)?;
        #[cfg(target_endian = "little")]
        {
            Ok(read_pod_le(raw, n))
        }
        #[cfg(not(target_endian = "little"))]
        {
            Ok(raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
        }
    }

    fn u32_vec(&mut self) -> Result<Vec<u32>, String> {
        let n = self.u32()? as usize;
        let raw = self.take(n.checked_mul(4).ok_or("CheckedPack: u32 vec overflow")?)?;
        #[cfg(target_endian = "little")]
        {
            Ok(read_pod_le(raw, n))
        }
        #[cfg(not(target_endian = "little"))]
        {
            Ok(raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        }
    }

    fn u64_vec(&mut self) -> Result<Vec<u64>, String> {
        let n = self.u32()? as usize;
        let raw = self.take(n.checked_mul(8).ok_or("CheckedPack: u64 vec overflow")?)?;
        #[cfg(target_endian = "little")]
        {
            Ok(read_pod_le(raw, n))
        }
        #[cfg(not(target_endian = "little"))]
        {
            Ok(raw.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect())
        }
    }

    fn bool_vec(&mut self) -> Result<Vec<bool>, String> {
        let n = self.u32()? as usize;
        let raw = self.take(n)?;
        let mut out = Vec::with_capacity(n);
        for &b in raw {
            match b {
                0 => out.push(false),
                1 => out.push(true),
                x => return Err(format!("CheckedPack: invalid bool {x}")),
            }
        }
        Ok(out)
    }

    fn u32_pair_vec(&mut self) -> Result<Vec<(u32, u32)>, String> {
        let n = self.u32()? as usize;
        let raw = self.take(n.checked_mul(8).ok_or("CheckedPack: pair vec overflow")?)?;
        Ok(raw
            .chunks_exact(8)
            .map(|c| (u32::from_le_bytes(c[0..4].try_into().unwrap()), u32::from_le_bytes(c[4..8].try_into().unwrap())))
            .collect())
    }

    fn u32_arr2_vec(&mut self) -> Result<Vec<[u32; 2]>, String> {
        let n = self.u32()? as usize;
        let raw = self.take(n.checked_mul(8).ok_or("CheckedPack: arr2 vec overflow")?)?;
        #[cfg(target_endian = "little")]
        {
            Ok(read_pod_le(raw, n))
        }
        #[cfg(not(target_endian = "little"))]
        {
            Ok(raw
                .chunks_exact(8)
                .map(|c| [u32::from_le_bytes(c[0..4].try_into().unwrap()), u32::from_le_bytes(c[4..8].try_into().unwrap())])
                .collect())
        }
    }

    fn u32_arr3_vec(&mut self) -> Result<Vec<[u32; 3]>, String> {
        let n = self.u32()? as usize;
        let raw = self.take(n.checked_mul(12).ok_or("CheckedPack: arr3 vec overflow")?)?;
        #[cfg(target_endian = "little")]
        {
            Ok(read_pod_le(raw, n))
        }
        #[cfg(not(target_endian = "little"))]
        {
            Ok(raw
                .chunks_exact(12)
                .map(|c| {
                    [
                        u32::from_le_bytes(c[0..4].try_into().unwrap()),
                        u32::from_le_bytes(c[4..8].try_into().unwrap()),
                        u32::from_le_bytes(c[8..12].try_into().unwrap()),
                    ]
                })
                .collect())
        }
    }

    fn map_u32_u32(&mut self) -> Result<FxMap<u32, u32>, String> {
        let n = self.u32()? as usize;
        let mut m = FxMap::default();
        m.reserve(n);
        for _ in 0..n {
            let k = self.u32()?;
            let v = self.u32()?;
            m.insert(k, v);
        }
        Ok(m)
    }

    fn map_u32_vec_u32(&mut self) -> Result<FxMap<u32, Vec<u32>>, String> {
        let n = self.u32()? as usize;
        let mut m = FxMap::default();
        m.reserve(n);
        for _ in 0..n {
            let k = self.u32()?;
            let v = self.u32_vec()?;
            m.insert(k, v);
        }
        Ok(m)
    }

    fn map_u32_vec_pair(&mut self) -> Result<FxMap<u32, Vec<(u32, u32)>>, String> {
        let n = self.u32()? as usize;
        let mut m = FxMap::default();
        m.reserve(n);
        for _ in 0..n {
            let k = self.u32()?;
            let v = self.u32_pair_vec()?;
            m.insert(k, v);
        }
        Ok(m)
    }

    fn map_pair_u32(&mut self) -> Result<FxMap<(u32, u32), u32>, String> {
        let n = self.u32()? as usize;
        let mut m = FxMap::default();
        m.reserve(n);
        for _ in 0..n {
            let a = self.u32()?;
            let b = self.u32()?;
            let v = self.u32()?;
            m.insert((a, b), v);
        }
        Ok(m)
    }

    fn map_pair_vec_pair(&mut self) -> Result<FxMap<(u32, u32), Vec<(u32, u32)>>, String> {
        let n = self.u32()? as usize;
        let mut m = FxMap::default();
        m.reserve(n);
        for _ in 0..n {
            let a = self.u32()?;
            let b = self.u32()?;
            let v = self.u32_pair_vec()?;
            m.insert((a, b), v);
        }
        Ok(m)
    }
}

fn encode_tcx(tcx: &Tcx) -> Vec<u8> {
    let v = tcx.view();
    let total_ents = v.base_ents.len() + v.own_ents.len();
    let total_pool = v.base_pool.len() + v.own_pool.len();
    let mut e = Enc::new(8 + total_ents * 16 + total_pool * 4);
    e.u32(total_ents as u32);
    #[cfg(target_endian = "little")]
    {
        extend_pod_le(&mut e.buf, v.base_ents);
        extend_pod_le(&mut e.buf, v.own_ents);
    }
    #[cfg(not(target_endian = "little"))]
    for &[a, b, c, d] in v.base_ents.iter().chain(v.own_ents.iter()) {
        e.u32(a);
        e.u32(b);
        e.u32(c);
        e.u32(d);
    }
    e.u32(total_pool as u32);
    #[cfg(target_endian = "little")]
    {
        extend_pod_le(&mut e.buf, v.base_pool);
        extend_pod_le(&mut e.buf, v.own_pool);
    }
    #[cfg(not(target_endian = "little"))]
    for &w in v.base_pool.iter().chain(v.own_pool.iter()) {
        e.u32(w);
    }
    e.buf
}

fn decode_tcx(bytes: &[u8]) -> Result<Tcx, String> {
    let mut d = Dec::new(bytes);
    let n_ents = d.u32()? as usize;
    let raw_ents = d.take(n_ents.checked_mul(16).ok_or("CheckedPack: tcx ents overflow")?)?;
    #[cfg(target_endian = "little")]
    let ents: Vec<[u32; 4]> = read_pod_le(raw_ents, n_ents);
    #[cfg(not(target_endian = "little"))]
    let ents: Vec<[u32; 4]> = raw_ents
        .chunks_exact(16)
        .map(|c| {
            [
                u32::from_le_bytes(c[0..4].try_into().unwrap()),
                u32::from_le_bytes(c[4..8].try_into().unwrap()),
                u32::from_le_bytes(c[8..12].try_into().unwrap()),
                u32::from_le_bytes(c[12..16].try_into().unwrap()),
            ]
        })
        .collect();
    let pool = d.u32_vec()?;
    if d.pos != bytes.len() {
        return Err("CheckedPack: trailing bytes in tcx section".into());
    }
    Ok(Tcx::from_frozen_tables(&ents, &pool))
}

fn encode_world(w: &World) -> Vec<u8> {
    let mut e = Enc::new(w.defs.len() * 48 + w.preds.len() * 17 + w.impls.len() * 29 + 1024);
    e.u32(w.defs.len() as u32);
    e.buf.reserve(w.defs.len() * 16);
    for d in &w.defs {
        e.u32(d.kind);
        e.u32(d.parent);
        e.u32(d.name);
        e.u32(d.node);
    }
    e.u32_slice(&w.gen_total);
    e.u32_slice(&w.gen_own);
    e.u32_slice(&w.ty_of);
    e.bytes(&w.lang);
    e.u32_slice(&w.dflags);
    e.u32_slice(&w.pred_first);
    e.u32_slice(&w.pred_count);
    e.u32(w.preds.len() as u32);
    e.buf.reserve(w.preds.len() * 17);
    for p in &w.preds {
        e.u32(p.kind);
        e.u32(p.tags);
        e.bool(p.neg);
        e.u32(p.a);
        e.u32(p.b);
    }
    e.u32(w.impls.len() as u32);
    e.buf.reserve(w.impls.len() * 29);
    for im in &w.impls {
        e.u32(im.def);
        e.u32(im.trait_def);
        e.u32(im.self_ty);
        e.u32(im.flags);
        e.u32(im.simp);
        e.u32(im.tref);
        e.u32(im.node);
        e.bool(im.reservation);
    }
    e.u32_slice(&w.impl_krate);
    e.u32(w.crate_deps.len() as u32);
    for row in &w.crate_deps {
        e.u64_slice(row);
    }
    e.u32_slice(&w.impl_trait);
    e.u32_arr3_slice(&w.tent);
    e.u32_arr3_slice(&w.tseg);
    e.u32_slice(&w.spec_parent);
    e.map_pair_u32(&w.assoc);
    e.map_u32_vec_u32(&w.fields);
    e.u32_slice(&w.lang_def.0);
    e.map_u32_vec_u32(&w.trait_fns);
    e.map_u32_vec_u32(&w.trait_tys);
    e.map_u32_vec_u32(&w.trait_params);
    e.u32(w.envs.len() as u32);
    for env in &w.envs {
        e.u32(env.len() as u32);
        for c in env {
            match *c {
                Clause::Trait { trait_def, args } => {
                    e.u8(0);
                    e.u32(trait_def);
                    e.u32(args);
                }
                Clause::Proj { item, args, term } => {
                    e.u8(1);
                    e.u32(item);
                    e.u32(args);
                    e.u32(term);
                }
            }
        }
    }
    e.map_u32_u32(&w.env_of);
    e.map_u32_u32(&w.discr_ty);
    e.buf
}

fn decode_world(bytes: &[u8]) -> Result<World, String> {
    let mut d = Dec::new(bytes);
    let mut w = World::default();
    let n_defs = d.u32()? as usize;
    let raw_defs = d.take(n_defs.checked_mul(16).ok_or("CheckedPack: defs overflow")?)?;
    w.defs = raw_defs
        .chunks_exact(16)
        .map(|c| DefInfo {
            kind: u32::from_le_bytes(c[0..4].try_into().unwrap()),
            parent: u32::from_le_bytes(c[4..8].try_into().unwrap()),
            name: u32::from_le_bytes(c[8..12].try_into().unwrap()),
            node: u32::from_le_bytes(c[12..16].try_into().unwrap()),
        })
        .collect();
    w.gen_total = d.u32_vec()?;
    w.gen_own = d.u32_vec()?;
    w.ty_of = d.u32_vec()?;
    w.lang = d.bytes()?;
    w.dflags = d.u32_vec()?;
    w.pred_first = d.u32_vec()?;
    w.pred_count = d.u32_vec()?;
    let n_preds = d.u32()? as usize;
    let raw_preds = d.take(n_preds.checked_mul(17).ok_or("CheckedPack: preds overflow")?)?;
    w.preds = Vec::with_capacity(n_preds);
    for c in raw_preds.chunks_exact(17) {
        w.preds.push(Pred {
            kind: u32::from_le_bytes(c[0..4].try_into().unwrap()),
            tags: u32::from_le_bytes(c[4..8].try_into().unwrap()),
            neg: match c[8] {
                0 => false,
                1 => true,
                x => return Err(format!("CheckedPack: invalid pred neg {x}")),
            },
            a: u32::from_le_bytes(c[9..13].try_into().unwrap()),
            b: u32::from_le_bytes(c[13..17].try_into().unwrap()),
        });
    }
    let n_impls = d.u32()? as usize;
    let raw_impls = d.take(n_impls.checked_mul(29).ok_or("CheckedPack: impls overflow")?)?;
    w.impls = Vec::with_capacity(n_impls);
    for c in raw_impls.chunks_exact(29) {
        w.impls.push(ImplRec {
            def: u32::from_le_bytes(c[0..4].try_into().unwrap()),
            trait_def: u32::from_le_bytes(c[4..8].try_into().unwrap()),
            self_ty: u32::from_le_bytes(c[8..12].try_into().unwrap()),
            flags: u32::from_le_bytes(c[12..16].try_into().unwrap()),
            simp: u32::from_le_bytes(c[16..20].try_into().unwrap()),
            tref: u32::from_le_bytes(c[20..24].try_into().unwrap()),
            node: u32::from_le_bytes(c[24..28].try_into().unwrap()),
            reservation: match c[28] {
                0 => false,
                1 => true,
                x => return Err(format!("CheckedPack: invalid impl reservation {x}")),
            },
        });
    }
    w.impl_krate = d.u32_vec()?;
    let n_cd = d.u32()? as usize;
    w.crate_deps = Vec::with_capacity(n_cd);
    for _ in 0..n_cd {
        w.crate_deps.push(d.u64_vec()?);
    }
    w.impl_trait = d.u32_vec()?;
    w.tent = d.u32_arr3_vec()?;
    w.tseg = d.u32_arr3_vec()?;
    w.spec_parent = d.u32_vec()?;
    w.assoc = d.map_pair_u32()?;
    w.fields = d.map_u32_vec_u32()?;
    let ld = d.u32_vec()?;
    let mut lang_arr = LangDefs::default();
    if ld.len() != lang_arr.0.len() {
        return Err(format!("CheckedPack: lang_def len mismatch ({} vs {})", ld.len(), lang_arr.0.len()));
    }
    lang_arr.0.copy_from_slice(&ld);
    w.lang_def = lang_arr;
    w.trait_fns = d.map_u32_vec_u32()?;
    w.trait_tys = d.map_u32_vec_u32()?;
    w.trait_params = d.map_u32_vec_u32()?;
    let n_envs = d.u32()? as usize;
    let mut envs = Vec::with_capacity(n_envs);
    for _ in 0..n_envs {
        let m = d.u32()? as usize;
        let mut env = Vec::with_capacity(m);
        for _ in 0..m {
            match d.u8()? {
                0 => env.push(Clause::Trait { trait_def: d.u32()?, args: d.u32()? }),
                1 => env.push(Clause::Proj { item: d.u32()?, args: d.u32()?, term: d.u32()? }),
                t => return Err(format!("CheckedPack: invalid Clause tag {t}")),
            }
        }
        envs.push(env);
    }
    let env_of = d.map_u32_u32()?;
    w.set_envs(envs, env_of);
    w.discr_ty = d.map_u32_u32()?;
    if d.pos != bytes.len() {
        return Err("CheckedPack: trailing bytes in world section".into());
    }
    Ok(w)
}

fn encode_facts(f: &Facts) -> Vec<u8> {
    let (parent, seg, text, hash) = f.paths.raw_parts();
    let mut e = Enc::new(parent.len() * 40 + text.len() + f.syms.len() * 16 + 1024);
    e.u32_slice(parent);
    e.u32_pair_slice(seg);
    e.bytes(text);
    e.u64_slice(hash);

    e.map_u32_vec_u32(&f.fields);
    e.map_u32_vec_u32(&f.variants);
    e.map_sorted(&f.discriminants, |enc, k, &v| {
        enc.u32(k);
        enc.bool(v.is_some());
        if let Some(n) = v {
            enc.buf.extend_from_slice(&n.to_le_bytes());
        }
    });
    e.bytes(&f.ctor);
    e.bool_slice(&f.has_self);
    e.map_u32_u32(&f.param_index);
    e.map_u32_vec_u32(&f.param_defs);
    e.map_u32_vec_u32(&f.const_params);
    e.map_u32_u32(&f.param_default);
    e.map_sorted(&f.lifetimes, |enc, k, &v| {
        enc.u32(k);
        enc.u8(v);
    });
    e.map_u32_u32(&f.const_param_ty);
    e.map_u32_vec_u32(&f.inherent);
    e.map_u32_vec_pair(&f.methods_by_name);
    e.map_pair_vec_pair(&f.inherent_methods);
    e.map_u32_vec_u32(&f.scope_traits);
    e.u32_slice(&f.module_of);
    e.map_u32_u32(&f.field_vis);
    e.u32_slice(&f.krate);
    // Flat string blob for `syms`: 1 contiguous byte slice + length table (streamed directly, 0 temp Vecs).
    let n_syms = f.syms.len() as u32;
    let total_sym_bytes: usize = f.syms.iter().map(String::len).sum();
    e.buf.reserve(12 + f.syms.len() * 4 + total_sym_bytes);
    e.u32(n_syms);
    e.u32(n_syms);
    for s in &f.syms {
        e.u32(s.len() as u32);
    }
    e.u32(total_sym_bytes as u32);
    for s in &f.syms {
        e.buf.extend_from_slice(s.as_bytes());
    }

    e.u32(f.sym_static);
    e.u32(f.sym_anon);
    e.u32_slice(&f.gen_total);
    e.u32_slice(&f.parents);
    e.u32_slice(&f.names);
    e.u32(f.impl_sym);
    e.map_u32_vec_u32(&f.body_traits);
    e.map_u32_vec_pair(&f.block_traits);
    e.u32_pair_slice(&f.sig_consts);
    e.map_sorted(&f.unstable, |enc, k, v| {
        enc.u32(k);
        enc.str(v);
    });
    e.map_u32_vec_u32(&f.legacy_const);
    e.u32(f.crate_features.len() as u32);
    for feats in &f.crate_features {
        e.u32(feats.len() as u32);
        for s in feats {
            e.str(s);
        }
    }
    e.u16_slice(&f.crate_edition);
    e.map_sorted(&f.deleg, |enc, k, dg| {
        enc.u32(k);
        enc.u32(dg.node);
        enc.u32(dg.reuse);
        enc.u32(dg.callee);
        enc.u32_slice(&dg.args);
        enc.bool(dg.method);
        enc.bool(dg.target);
        enc.bool(dg.glob);
        enc.bool_slice(&dg.mapped);
        enc.bool(dg.wrap);
        enc.u32(dg.ctx);
        enc.u32(dg.n_inputs);
        enc.u32(dg.n_explicit);
        enc.str(&dg.error);
    });
    e.map_u32_vec_u32(&f.own_idents);
    e.map_u32_vec_u32(&f.tait_definers);
    e.buf
}

fn decode_facts(bytes: &[u8]) -> Result<Facts, String> {
    let mut d = Dec::new(bytes);
    let p_parent = d.u32_vec()?;
    let p_seg = d.u32_pair_vec()?;
    let p_text = d.bytes()?;
    let p_hash = d.u64_vec()?;
    let paths = DefPaths::from_raw_parts(p_parent, p_seg, p_text, p_hash);

    let fields = d.map_u32_vec_u32()?;
    let variants = d.map_u32_vec_u32()?;
    let n_discr = d.u32()? as usize;
    let mut discriminants = FxMap::default();
    discriminants.reserve(n_discr);
    for _ in 0..n_discr {
        let k = d.u32()?;
        let v = if d.bool()? { Some(i128::from_le_bytes(d.take(16)?.try_into().unwrap())) } else { None };
        discriminants.insert(k, v);
    }
    let ctor = d.bytes()?;
    let has_self = d.bool_vec()?;
    let param_index = d.map_u32_u32()?;
    let param_defs = d.map_u32_vec_u32()?;
    let const_params = d.map_u32_vec_u32()?;
    let param_default = d.map_u32_u32()?;
    let n_lt = d.u32()? as usize;
    let mut lifetimes = FxMap::default();
    lifetimes.reserve(n_lt);
    for _ in 0..n_lt {
        let k = d.u32()?;
        let v = d.u8()?;
        lifetimes.insert(k, v);
    }
    let const_param_ty = d.map_u32_u32()?;
    let inherent = d.map_u32_vec_u32()?;
    let methods_by_name = d.map_u32_vec_pair()?;
    let inherent_methods = d.map_pair_vec_pair()?;
    let scope_traits = d.map_u32_vec_u32()?;
    let module_of = d.u32_vec()?;
    let field_vis = d.map_u32_u32()?;
    let krate = d.u32_vec()?;

    let n_syms = d.u32()? as usize;
    let sym_lens = d.u32_vec()?;
    if sym_lens.len() != n_syms {
        return Err("CheckedPack: syms length table mismatch".into());
    }
    let sym_blob_len = d.u32()? as usize;
    let sym_blob = d.take(sym_blob_len)?;
    let sym_str = std::str::from_utf8(sym_blob).map_err(|e| format!("CheckedPack: invalid syms utf8: {e}"))?;
    let mut syms = Vec::with_capacity(n_syms);
    let mut off = 0usize;
    for len in sym_lens {
        let end = off.checked_add(len as usize).ok_or("CheckedPack: syms offset overflow")?;
        let s = sym_str.get(off..end).ok_or("CheckedPack: syms slice out of bounds")?;
        syms.push(s.to_owned());
        off = end;
    }

    let sym_static = d.u32()?;
    let sym_anon = d.u32()?;
    let gen_total = d.u32_vec()?;
    let parents = d.u32_vec()?;
    let names = d.u32_vec()?;
    let impl_sym = d.u32()?;
    let body_traits = d.map_u32_vec_u32()?;
    let block_traits = d.map_u32_vec_pair()?;
    let sig_consts = d.u32_pair_vec()?;
    let n_unst = d.u32()? as usize;
    let mut unstable = FxMap::default();
    unstable.reserve(n_unst);
    for _ in 0..n_unst {
        let k = d.u32()?;
        let v = d.str()?;
        unstable.insert(k, v);
    }
    let legacy_const = d.map_u32_vec_u32()?;
    let n_cf = d.u32()? as usize;
    let mut crate_features = Vec::with_capacity(n_cf);
    for _ in 0..n_cf {
        let m = d.u32()? as usize;
        let mut v = Vec::with_capacity(m);
        for _ in 0..m {
            v.push(d.str()?);
        }
        crate_features.push(v);
    }
    let crate_edition = d.u16_vec()?;
    let n_deleg = d.u32()? as usize;
    let mut deleg = FxMap::default();
    deleg.reserve(n_deleg);
    for _ in 0..n_deleg {
        let k = d.u32()?;
        let dg = Deleg {
            node: d.u32()?,
            reuse: d.u32()?,
            callee: d.u32()?,
            args: d.u32_vec()?,
            method: d.bool()?,
            target: d.bool()?,
            glob: d.bool()?,
            mapped: d.bool_vec()?,
            wrap: d.bool()?,
            ctx: d.u32()?,
            n_inputs: d.u32()?,
            n_explicit: d.u32()?,
            error: d.str()?,
        };
        deleg.insert(k, dg);
    }
    let own_idents = d.map_u32_vec_u32()?;
    let tait_definers = d.map_u32_vec_u32()?;
    if d.pos != bytes.len() {
        return Err("CheckedPack: trailing bytes in facts section".into());
    }

    Ok(Facts {
        paths,
        fields,
        variants,
        discriminants,
        ctor,
        has_self,
        param_index,
        param_defs,
        const_params,
        param_default,
        lifetimes,
        const_param_ty,
        inherent,
        methods_by_name,
        inherent_methods,
        scope_traits,
        module_of,
        field_vis,
        krate,
        syms,
        sym_static,
        sym_anon,
        gen_total,
        parents,
        names,
        impl_sym,
        body_traits,
        block_traits,
        sig_consts,
        unstable,
        legacy_const,
        crate_features,
        crate_edition,
        deleg,
        own_idents,
        tait_definers,
    })
}

fn encode_body(e: &mut Enc, b: &Body) {
    e.u32(b.def);
    e.u32(b.ret_override);
    e.u32(b.sig_len);
    e.u16_slice(&b.kind);
    e.u32_slice(&b.flags);
    e.u32_slice(&b.payload);
    e.u32_slice(&b.size);
    e.u32_slice(&b.parent);
    e.u32_arr2_slice(&b.span);
    e.u32_slice(&b.tok);
    e.u32_slice(&b.res);
    e.u32_slice(&b.rest);
    e.bytes(&b.lit);
    e.u32_slice(&b.suffix);
    e.u64_slice(&b.litval);
    e.u32_slice(&b.alias);
    e.u32_slice(&b.old);
    e.u32(b.n_items);
    e.u32(b.n_unexpanded);
    e.bytes(&b.lits);
    e.u32_arr3_slice(&b.block_traits);
    e.u32(b.fmt_reqs.len() as u32);
    for &(n, idx, code) in &b.fmt_reqs {
        e.u32(n);
        e.u16(idx);
        e.u8(code);
    }
    e.bool(b.wk);
}

fn decode_body(d: &mut Dec<'_>) -> Result<Body, String> {
    let def = d.u32()?;
    let ret_override = d.u32()?;
    let sig_len = d.u32()?;
    let kind = d.u16_vec()?;
    let flags = d.u32_vec()?;
    let payload = d.u32_vec()?;
    let size = d.u32_vec()?;
    let parent = d.u32_vec()?;
    let span = d.u32_arr2_vec()?;
    let tok = d.u32_vec()?;
    let res = d.u32_vec()?;
    let rest = d.u32_vec()?;
    let lit = d.bytes()?;
    let suffix = d.u32_vec()?;
    let litval = d.u64_vec()?;
    let alias = d.u32_vec()?;
    let old = d.u32_vec()?;
    let n_items = d.u32()?;
    let n_unexpanded = d.u32()?;
    let lits = d.bytes()?;
    let block_traits = d.u32_arr3_vec()?;
    let n_fmt = d.u32()? as usize;
    let mut fmt_reqs = Vec::with_capacity(n_fmt);
    for _ in 0..n_fmt {
        fmt_reqs.push((d.u32()?, d.u16()?, d.u8()?));
    }
    let wk = d.bool()?;
    Ok(Body {
        def,
        ret_override,
        sig_len,
        kind,
        flags,
        payload,
        size,
        parent,
        span,
        tok,
        res,
        rest,
        lit,
        suffix,
        litval,
        alias,
        old,
        n_items,
        n_unexpanded,
        lits,
        block_traits,
        fmt_reqs,
        wk,
    })
}

fn encode_adj(e: &mut Enc, a: Adj) {
    match a {
        Adj::NeverToAny => e.u8(0),
        Adj::Deref { overloaded: false } => e.u8(1),
        Adj::Deref { overloaded: true } => e.u8(2),
        Adj::Borrow { mutable: false } => e.u8(3),
        Adj::Borrow { mutable: true } => e.u8(4),
        Adj::Unsize => e.u8(5),
        Adj::Reify => e.u8(6),
        Adj::ClosureFnPtr => e.u8(7),
        Adj::MutToConst => e.u8(8),
    }
}

fn decode_adj(d: &mut Dec<'_>) -> Result<Adj, String> {
    match d.u8()? {
        0 => Ok(Adj::NeverToAny),
        1 => Ok(Adj::Deref { overloaded: false }),
        2 => Ok(Adj::Deref { overloaded: true }),
        3 => Ok(Adj::Borrow { mutable: false }),
        4 => Ok(Adj::Borrow { mutable: true }),
        5 => Ok(Adj::Unsize),
        6 => Ok(Adj::Reify),
        7 => Ok(Adj::ClosureFnPtr),
        8 => Ok(Adj::MutToConst),
        x => Err(format!("CheckedPack: invalid Adj tag {x}")),
    }
}

fn encode_typed_body(e: &mut Enc, tb: &TypedBody) {
    encode_body(e, &tb.body);
    e.u32(tb.def);
    e.u32_slice(&tb.ty);
    e.u32_slice(&tb.pexp);
    e.bytes(&tb.bm);
    e.map_sorted(&tb.callee, |enc, k, (def, args)| {
        enc.u32(k);
        enc.u32(*def);
        enc.u32_slice(args);
    });
    e.map_sorted(&tb.adj, |enc, k, adjs| {
        enc.u32(k);
        enc.u32(adjs.len() as u32);
        for &a in adjs {
            encode_adj(enc, a);
        }
    });
    e.map_u32_u32(&tb.padj);
    e.map_u32_u32(&tb.pderef);
    e.map_u32_u32(&tb.coerce_to);
    e.u32(tb.closures.len() as u32);
    for cl in &tb.closures {
        e.u32(cl.def);
        e.u32(cl.node);
        e.u8(cl.kind);
        e.u32(cl.caps.len() as u32);
        for cap in &cl.caps {
            e.u32(cap.var);
            e.u32(cap.projs.len() as u32);
            for pk in &cap.projs {
                match *pk {
                    PK::Deref => e.u8(0),
                    PK::Field(f, v) => {
                        e.u8(1);
                        e.u32(f);
                        e.u32(v);
                    }
                    PK::Index => e.u8(2),
                    PK::Subslice => e.u8(3),
                }
            }
            e.u8(cap.kind);
            e.u32(cap.place_ty);
            e.u32(cap.field_ty);
        }
        e.u32(cl.ty);
        e.u32_slice(&cl.params);
        e.u32(cl.ret);
    }
    e.u32_slice(&tb.params);
    e.u32(tb.ret);
    match &tb.unsupported {
        None => e.u8(0),
        Some(s) => {
            e.u8(1);
            e.str(s);
        }
    }
    e.u32(tb.errors.len() as u32);
    for err in &tb.errors {
        e.u8(err.kind);
        e.u32(err.node);
        e.str(&err.msg);
    }
}

fn decode_typed_body(d: &mut Dec<'_>) -> Result<TypedBody, String> {
    let body = decode_body(d)?;
    let def = d.u32()?;
    let ty = d.u32_vec()?;
    let pexp = d.u32_vec()?;
    let bm = d.bytes()?;
    let n_cal = d.u32()? as usize;
    let mut callee = FxMap::default();
    callee.reserve(n_cal);
    for _ in 0..n_cal {
        let k = d.u32()?;
        let cdef = d.u32()?;
        let args = d.u32_vec()?;
        callee.insert(k, (cdef, args));
    }
    let n_adj = d.u32()? as usize;
    let mut adj = FxMap::default();
    adj.reserve(n_adj);
    for _ in 0..n_adj {
        let k = d.u32()?;
        let m = d.u32()? as usize;
        let mut v = Vec::with_capacity(m);
        for _ in 0..m {
            v.push(decode_adj(d)?);
        }
        adj.insert(k, v);
    }
    let padj = d.map_u32_u32()?;
    let pderef = d.map_u32_u32()?;
    let coerce_to = d.map_u32_u32()?;
    let n_cl = d.u32()? as usize;
    let mut closures = Vec::with_capacity(n_cl);
    for _ in 0..n_cl {
        let cdef = d.u32()?;
        let node = d.u32()?;
        let kind = d.u8()?;
        let n_caps = d.u32()? as usize;
        let mut caps = Vec::with_capacity(n_caps);
        for _ in 0..n_caps {
            let var = d.u32()?;
            let n_projs = d.u32()? as usize;
            let mut projs = Vec::with_capacity(n_projs);
            for _ in 0..n_projs {
                match d.u8()? {
                    0 => projs.push(PK::Deref),
                    1 => projs.push(PK::Field(d.u32()?, d.u32()?)),
                    2 => projs.push(PK::Index),
                    3 => projs.push(PK::Subslice),
                    x => return Err(format!("CheckedPack: invalid PK tag {x}")),
                }
            }
            let ckind = d.u8()?;
            let place_ty = d.u32()?;
            let field_ty = d.u32()?;
            caps.push(CapT { var, projs, kind: ckind, place_ty, field_ty });
        }
        let cty = d.u32()?;
        let params = d.u32_vec()?;
        let ret = d.u32()?;
        closures.push(ClosT { def: cdef, node, kind, caps, ty: cty, params, ret });
    }
    let params = d.u32_vec()?;
    let ret = d.u32()?;
    let unsupported = match d.u8()? {
        0 => None,
        1 => Some(d.str()?),
        x => return Err(format!("CheckedPack: invalid Option tag {x}")),
    };
    let n_err = d.u32()? as usize;
    let mut errors = Vec::with_capacity(n_err);
    for _ in 0..n_err {
        errors.push(TypeErr { kind: d.u8()?, node: d.u32()?, msg: d.str()? });
    }
    Ok(TypedBody {
        body,
        def,
        ty,
        pexp,
        bm,
        callee,
        adj,
        padj,
        pderef,
        coerce_to,
        closures,
        params,
        ret,
        unsupported,
        errors,
    })
}

fn intern_kind_name(name: &str) -> &'static str {
    concorde_syntax::ast::ALL.iter().find(|&&(n, _)| n == name).map_or("?", |&(n, _)| n)
}

fn encode_verdict(e: &mut Enc, v: &Verdict) {
    match v {
        Verdict::Clean => e.u8(0),
        Verdict::Unsupported(s) => {
            e.u8(1);
            e.str(s);
        }
        Verdict::TypeError(s) => {
            e.u8(2);
            e.str(s);
        }
        Verdict::ErrorType(s) => {
            e.u8(3);
            e.str(s);
        }
        Verdict::InferLeft(s) => {
            e.u8(4);
            e.str(s);
        }
    }
}

fn decode_verdict(d: &mut Dec<'_>) -> Result<Verdict, String> {
    match d.u8()? {
        0 => Ok(Verdict::Clean),
        1 => Ok(Verdict::Unsupported(d.str()?)),
        2 => Ok(Verdict::TypeError(d.str()?)),
        3 => Ok(Verdict::ErrorType(intern_kind_name(&d.str()?))),
        4 => Ok(Verdict::InferLeft(intern_kind_name(&d.str()?))),
        x => Err(format!("CheckedPack: invalid Verdict tag {x}")),
    }
}

fn encode_entries(entries: &[CheckedEntry]) -> Vec<u8> {
    let mut e = Enc::new(4 + entries.len() * 512);
    e.u32(entries.len() as u32);
    for ent in entries {
        e.u32(ent.def);
        encode_verdict(&mut e, &ent.verdict);
        encode_typed_body(&mut e, &ent.typed);
    }
    e.buf
}

fn decode_entries(bytes: &[u8]) -> Result<(Vec<CheckedEntry>, FxMap<u32, usize>), String> {
    let mut d = Dec::new(bytes);
    let n_entries = d.u32()? as usize;
    let mut entries = Vec::with_capacity(n_entries);
    let mut by_def = FxMap::default();
    by_def.reserve(n_entries);
    for idx in 0..n_entries {
        let def = d.u32()?;
        let verdict = decode_verdict(&mut d)?;
        let typed = decode_typed_body(&mut d)?;
        by_def.insert(def, idx);
        entries.push(CheckedEntry { def, verdict, typed });
    }
    if d.pos != bytes.len() {
        return Err("CheckedPack: trailing bytes in entries section".into());
    }
    Ok((entries, by_def))
}

pub(super) fn encode_pack(pack: &CheckedPack) -> Vec<u8> {
    let (s_tcx, s_world, s_facts, s_entries) = if pack.world.defs.len() >= 4096 {
        std::thread::scope(|sc| {
            let h_tcx = sc.spawn(|| encode_tcx(&pack.tcx));
            let h_world = sc.spawn(|| encode_world(&pack.world));
            let h_facts = sc.spawn(|| encode_facts(&pack.facts));
            let s_entries = encode_entries(&pack.entries);
            (h_tcx.join().unwrap(), h_world.join().unwrap(), h_facts.join().unwrap(), s_entries)
        })
    } else {
        (
            encode_tcx(&pack.tcx),
            encode_world(&pack.world),
            encode_facts(&pack.facts),
            encode_entries(&pack.entries),
        )
    };

    let header_est = 64 + pack.target.len() + pack.crates.len() * 32;
    let total = header_est + 16 + s_tcx.len() + s_world.len() + s_facts.len() + s_entries.len() + 8;
    let mut e = Enc::new(total);
    e.buf.extend_from_slice(&PACK_MAGIC);
    e.u32(PACK_VERSION);
    e.str(&pack.target);
    e.u32(pack.prefix_defs);
    e.u32(pack.next_closure_def);
    e.u32(pack.crates.len() as u32);
    for c in &pack.crates {
        e.u32(c.krate);
        e.str(&c.name);
        e.u16(c.edition);
        e.u64(c.fingerprint);
    }
    e.u32(s_tcx.len() as u32);
    e.u32(s_world.len() as u32);
    e.u32(s_facts.len() as u32);
    e.u32(s_entries.len() as u32);
    e.buf.extend_from_slice(&s_tcx);
    e.buf.extend_from_slice(&s_world);
    e.buf.extend_from_slice(&s_facts);
    e.buf.extend_from_slice(&s_entries);
    let checksum = fast_checksum64(&e.buf);
    e.u64(checksum);
    e.buf
}

pub(super) fn decode_pack(bytes: &[u8]) -> Result<CheckedPack, String> {
    decode_pack_opts(bytes, true)
}

pub(super) fn decode_pack_trusted(bytes: &[u8]) -> Result<CheckedPack, String> {
    decode_pack_opts(bytes, false)
}

fn decode_pack_opts(bytes: &[u8], verify_checksum: bool) -> Result<CheckedPack, String> {
    if bytes.len() < PACK_MAGIC.len() + 4 + 8 {
        return Err(format!("CheckedPack: truncated file ({} bytes)", bytes.len()));
    }
    let payload_end = bytes.len() - 8;
    if verify_checksum {
        let expected = u64::from_le_bytes(bytes[payload_end..].try_into().unwrap());
        let actual = fast_checksum64(&bytes[..payload_end]);
        if actual != expected {
            return Err(format!("CheckedPack: checksum mismatch (expected {expected:#018x}, got {actual:#018x})"));
        }
    }
    let mut d = Dec::new(&bytes[..payload_end]);
    let magic = d.take(PACK_MAGIC.len())?;
    if magic != PACK_MAGIC {
        return Err(format!("CheckedPack: bad magic {magic:?}"));
    }
    let ver = d.u32()?;
    if ver != PACK_VERSION {
        return Err(format!("CheckedPack: unsupported version {ver} (expected {PACK_VERSION})"));
    }
    let target = d.str()?;
    let prefix_defs = d.u32()?;
    let next_closure_def = d.u32()?;
    let n_crates = d.u32()? as usize;
    let mut crates = Vec::with_capacity(n_crates);
    for _ in 0..n_crates {
        crates.push(CrateStamp { krate: d.u32()?, name: d.str()?, edition: d.u16()?, fingerprint: d.u64()? });
    }
    let l_tcx = d.u32()? as usize;
    let l_world = d.u32()? as usize;
    let l_facts = d.u32()? as usize;
    let l_entries = d.u32()? as usize;
    let b_tcx = d.take(l_tcx)?;
    let b_world = d.take(l_world)?;
    let b_facts = d.take(l_facts)?;
    let b_entries = d.take(l_entries)?;
    if d.pos != payload_end {
        return Err(format!("CheckedPack: trailing garbage ({} unread bytes)", payload_end - d.pos));
    }

    let (tcx, world, facts, (entries, by_def)) = if prefix_defs >= 4096 {
        std::thread::scope(|sc| {
            let h_tcx = sc.spawn(|| decode_tcx(b_tcx));
            let h_world = sc.spawn(|| decode_world(b_world));
            let h_facts = sc.spawn(|| decode_facts(b_facts));
            let r_entries = decode_entries(b_entries);
            Ok::<_, String>((h_tcx.join().unwrap()?, h_world.join().unwrap()?, h_facts.join().unwrap()?, r_entries?))
        })?
    } else {
        (decode_tcx(b_tcx)?, decode_world(b_world)?, decode_facts(b_facts)?, decode_entries(b_entries)?)
    };

    let n_defs = world.defs.len() as u32;
    if next_closure_def > n_defs {
        crate::closure::note_closures_used(next_closure_def - n_defs);
    }
    Ok(CheckedPack {
        target,
        crates,
        prefix_defs,
        next_closure_def,
        facts,
        world,
        tcx,
        entries,
        by_def,
        lang: OnceLock::new(),
        sym_by_name: OnceLock::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use concorde_ty::consts::tk;
    use concorde_ty::interner::TyView;

    #[test]
    fn tcx_and_facts_streamed_syms_codec_roundtrip() {
        let mut tcx = Tcx::from_view(TyView { ents: &[[0; 4]], pool: &[0], n_types: 1 }, 1);
        let u32_ty = tcx.mk(tk::UINT, 32, 0);
        let ref_u32 = tcx.mk(tk::REF, u32_ty, 0);
        let tup = tcx.tuple(&[u32_ty, ref_u32]);
        tcx.freeze();

        let tcx_bytes = encode_tcx(&tcx);
        let mut tcx2 = decode_tcx(&tcx_bytes).expect("decode_tcx");
        assert_eq!(tcx2.flag_fixups_left(), 0);
        assert_eq!(tcx2.mk(tk::REF, u32_ty, 0), ref_u32);
        assert_eq!(tcx2.tuple(&[u32_ty, ref_u32]), tup);

        let mut facts = Facts::default();
        facts.syms = vec![String::new(), "alpha".into(), "beta_gamma".into(), "🦀".into()];
        facts.variants.insert(0, vec![1, 2, 3, 4]);
        facts.ctor.resize(5, 0);
        facts.names = (0..5).collect();
        facts.discriminants.insert(1, Some(-2));
        facts.discriminants.insert(3, None);
        let f_bytes = encode_facts(&facts);
        let facts2 = decode_facts(&f_bytes).expect("decode_facts");
        assert_eq!(facts2.syms, facts.syms);
        assert_eq!(facts2.variant_cast(0, 2, "u8"), Some(255));
        assert_eq!(facts2.variant_cast(0, 4, "u8"), None);
    }
}
