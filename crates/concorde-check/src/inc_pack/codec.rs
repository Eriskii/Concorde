//! Zero-dependency, parallel-section, bulk-LE deterministic binary codec for [`super::CheckedPack`].
//!
//! Layout (`PACK_VERSION = 4`):
//! - Magic (`b"CCKP\x00\x01"`, 6 bytes) + schema version (`u32`, 4 bytes)
//! - Header: target triple, `prefix_defs`, `next_closure_def`, crate stamps
//! - 5-section byte-length table `[tcx_len, world_len, facts_len, entries_len, sig_consts_len]` (`5 * u32`)
//! - Section 0: `Tcx` flat interner tables (`ents: [[u32; 4]]`, `pool: [u32]`)
//! - Section 1: `World` solver tables (all 25 public fields, maps sorted by key for byte-exact determinism)
//! - Section 2: `Facts` checker tables (all 35 fields including `DefPaths` raw parts with `LISTED_BIT` intact)
//! - Section 3: `CheckedEntry` vector (`def`, `Verdict`, `TypedBody` + flat `Body`)
//! - Section 4: `sig_consts` map (`(owner_def, header_node) -> TypedBody`, sorted by key for byte-exact determinism)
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
use std::hash::Hash;
use std::sync::{Arc, OnceLock};

const K0: u64 = 0x517c_c1b7_2722_0a95;
const K1: u64 = 0x9e37_79b9_7f4a_7c15;
const K2: u64 = 0xbf58_476d_1ce4_e5b9;
const K3: u64 = 0x94d0_49bb_1331_11eb;

#[inline]
fn le_u32(c: &[u8]) -> u32 {
    u32::from_le_bytes(c[..4].try_into().unwrap())
}

#[inline]
fn le_u64(c: &[u8]) -> u64 {
    u64::from_le_bytes(c[..8].try_into().unwrap())
}

/// Fast 4-lane 64-bit chunk hash (~25 GB/s per core on Apple Silicon).
#[inline]
fn hash_chunk(bytes: &[u8], seed: u64) -> u64 {
    let mut h0 = 0xcbf2_9ce4_8422_2325u64 ^ seed;
    let mut h1 = 0x8422_2325_cbf2_9ce4u64 ^ seed.wrapping_mul(K1);
    let mut h2 = 0x9e37_79b9_7f4a_7c15u64 ^ (bytes.len() as u64);
    let mut h3 = 0x517c_c1b7_2722_0a95u64 ^ seed.rotate_left(17);

    let mut chunks = bytes.chunks_exact(32);
    for c in chunks.by_ref() {
        h0 = (h0 ^ le_u64(&c[0..8])).wrapping_mul(K0);
        h1 = (h1 ^ le_u64(&c[8..16])).wrapping_mul(K1);
        h2 = (h2 ^ le_u64(&c[16..24])).wrapping_mul(K2);
        h3 = (h3 ^ le_u64(&c[24..32])).wrapping_mul(K3);
    }
    let mut rem8 = chunks.remainder().chunks_exact(8);
    for c in rem8.by_ref() {
        h0 = (h0.rotate_left(7) ^ le_u64(c)).wrapping_mul(K0);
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
    h ^ (h >> 33)
}

/// Deterministic parallel 64-bit integrity checksum over `bytes` (splits into 4 MiB stripes when large).
fn fast_checksum64(bytes: &[u8]) -> u64 {
    const STRIPE: usize = 4 * 1024 * 1024;
    if bytes.len() < STRIPE * 2 {
        return hash_chunk(bytes, 0);
    }
    let parts: Vec<&[u8]> = bytes.chunks(STRIPE).collect();
    let hashes: Vec<u64> = std::thread::scope(|sc| {
        let hs: Vec<_> = parts[..parts.len() - 1]
            .iter()
            .enumerate()
            .map(|(i, chunk)| sc.spawn(move || hash_chunk(chunk, (i as u64).wrapping_add(1))))
            .collect();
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
    acc ^ (acc >> 33)
}

/// Plain-old-data little-endian element with zero padding bytes, safe for bulk raw memcpy on LE targets.
trait PodLe: Copy {
    const SIZE: usize = std::mem::size_of::<Self>();
    #[cfg(not(target_endian = "little"))]
    fn write_le(self, dst: &mut Vec<u8>);
    #[cfg(not(target_endian = "little"))]
    fn read_le(c: &[u8]) -> Self;
}

macro_rules! impl_pod_int {
    ($($t:ty),+) => {$(
        impl PodLe for $t {
            #[cfg(not(target_endian = "little"))]
            fn write_le(self, dst: &mut Vec<u8>) { dst.extend_from_slice(&self.to_le_bytes()); }
            #[cfg(not(target_endian = "little"))]
            fn read_le(c: &[u8]) -> Self { <$t>::from_le_bytes(c.try_into().unwrap()) }
        }
    )+};
}
impl_pod_int!(u16, u32, u64);

impl<const N: usize> PodLe for [u32; N] {
    #[cfg(not(target_endian = "little"))]
    fn write_le(self, dst: &mut Vec<u8>) {
        for w in self {
            dst.extend_from_slice(&w.to_le_bytes());
        }
    }
    #[cfg(not(target_endian = "little"))]
    fn read_le(c: &[u8]) -> Self {
        std::array::from_fn(|i| le_u32(&c[i * 4..]))
    }
}

#[inline]
fn extend_pod_le<T: PodLe>(dst: &mut Vec<u8>, slice: &[T]) {
    #[cfg(target_endian = "little")]
    {
        let nbytes = std::mem::size_of_val(slice);
        if nbytes > 0 {
            // SAFETY: `PodLe` types are padding-free integer/array PODs with initialized bytes.
            let raw = unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), nbytes) };
            dst.extend_from_slice(raw);
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        dst.reserve(slice.len() * T::SIZE);
        for &v in slice {
            v.write_le(dst);
        }
    }
}

#[inline]
fn read_pod_le<T: PodLe>(raw: &[u8], count: usize) -> Vec<T> {
    #[cfg(target_endian = "little")]
    {
        let nbytes = count * T::SIZE;
        debug_assert_eq!(raw.len(), nbytes);
        let mut out = Vec::<T>::with_capacity(count);
        if nbytes > 0 {
            // SAFETY: `out` has capacity `count * T::SIZE`, `T: PodLe` accepts any bit pattern,
            // and `raw` is initialized.
            unsafe {
                std::ptr::copy_nonoverlapping(raw.as_ptr(), out.as_mut_ptr().cast::<u8>(), nbytes);
                out.set_len(count);
            }
        }
        out
    }
    #[cfg(not(target_endian = "little"))]
    {
        let _ = count;
        raw.chunks_exact(T::SIZE).map(T::read_le).collect()
    }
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
    fn pod_slice<T: PodLe>(&mut self, s: &[T]) {
        self.u32(s.len() as u32);
        extend_pod_le(&mut self.buf, s);
    }
    fn bool_slice(&mut self, s: &[bool]) {
        self.u32(s.len() as u32);
        self.buf.reserve(s.len());
        self.buf.extend(s.iter().map(|&b| u8::from(b)));
    }
    fn u32_pair_slice(&mut self, s: &[(u32, u32)]) {
        self.u32(s.len() as u32);
        self.buf.reserve(s.len() * 8);
        for &(a, b) in s {
            self.u32(a);
            self.u32(b);
        }
    }
    fn slice<T>(&mut self, s: &[T], mut f: impl FnMut(&mut Self, &T)) {
        self.u32(s.len() as u32);
        for item in s {
            f(self, item);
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
            e.pod_slice(v);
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
        Self::parse_bool(self.u8()?, "bool tag")
    }
    #[inline]
    fn parse_bool(b: u8, what: &str) -> Result<bool, String> {
        match b {
            0 => Ok(false),
            1 => Ok(true),
            x => Err(format!("CheckedPack: invalid {what} {x}")),
        }
    }
    #[inline]
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    #[inline]
    fn u32(&mut self) -> Result<u32, String> {
        Ok(le_u32(self.take(4)?))
    }
    #[inline]
    fn u64(&mut self) -> Result<u64, String> {
        Ok(le_u64(self.take(8)?))
    }
    fn bytes(&mut self) -> Result<Vec<u8>, String> {
        let n = self.u32()? as usize;
        Ok(self.take(n)?.to_vec())
    }
    fn str(&mut self) -> Result<String, String> {
        let n = self.u32()? as usize;
        std::str::from_utf8(self.take(n)?).map(str::to_string).map_err(|e| format!("CheckedPack: invalid utf8: {e}"))
    }
    fn pod_vec<T: PodLe>(&mut self) -> Result<Vec<T>, String> {
        let n = self.u32()? as usize;
        let raw = self.take(n.checked_mul(T::SIZE).ok_or("CheckedPack: pod vec overflow")?)?;
        Ok(read_pod_le(raw, n))
    }
    fn bool_vec(&mut self) -> Result<Vec<bool>, String> {
        let n = self.u32()? as usize;
        self.take(n)?.iter().map(|&b| Self::parse_bool(b, "bool")).collect()
    }
    fn u32_pair_vec(&mut self) -> Result<Vec<(u32, u32)>, String> {
        let n = self.u32()? as usize;
        let raw = self.take(n.checked_mul(8).ok_or("CheckedPack: pair vec overflow")?)?;
        Ok(raw.chunks_exact(8).map(|c| (le_u32(c), le_u32(&c[4..]))).collect())
    }
    fn vec<T>(&mut self, mut f: impl FnMut(&mut Self) -> Result<T, String>) -> Result<Vec<T>, String> {
        let n = self.u32()? as usize;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(f(self)?);
        }
        Ok(out)
    }
    fn map<K: Eq + Hash, V>(
        &mut self,
        mut f: impl FnMut(&mut Self) -> Result<(K, V), String>,
    ) -> Result<FxMap<K, V>, String> {
        let n = self.u32()? as usize;
        let mut m = FxMap::default();
        m.reserve(n);
        for _ in 0..n {
            let (k, v) = f(self)?;
            m.insert(k, v);
        }
        Ok(m)
    }
    fn map_u32_u32(&mut self) -> Result<FxMap<u32, u32>, String> {
        self.map(|d| Ok((d.u32()?, d.u32()?)))
    }
    fn map_u32_vec_u32(&mut self) -> Result<FxMap<u32, Vec<u32>>, String> {
        self.map(|d| Ok((d.u32()?, d.pod_vec()?)))
    }
    fn map_u32_vec_pair(&mut self) -> Result<FxMap<u32, Vec<(u32, u32)>>, String> {
        self.map(|d| Ok((d.u32()?, d.u32_pair_vec()?)))
    }
    fn map_pair_u32(&mut self) -> Result<FxMap<(u32, u32), u32>, String> {
        self.map(|d| Ok(((d.u32()?, d.u32()?), d.u32()?)))
    }
    fn map_pair_vec_pair(&mut self) -> Result<FxMap<(u32, u32), Vec<(u32, u32)>>, String> {
        self.map(|d| Ok(((d.u32()?, d.u32()?), d.u32_pair_vec()?)))
    }
    fn finish(&self, section: &str) -> Result<(), String> {
        if self.pos == self.src.len() {
            Ok(())
        } else {
            Err(format!("CheckedPack: trailing bytes in {section} section"))
        }
    }
}

fn encode_tcx(tcx: &Tcx) -> Vec<u8> {
    let v = tcx.view();
    let total_ents = v.base_ents.len() + v.own_ents.len();
    let total_pool = v.base_pool.len() + v.own_pool.len();
    let mut e = Enc::new(8 + total_ents * 16 + total_pool * 4);
    e.u32(total_ents as u32);
    extend_pod_le(&mut e.buf, v.base_ents);
    extend_pod_le(&mut e.buf, v.own_ents);
    e.u32(total_pool as u32);
    extend_pod_le(&mut e.buf, v.base_pool);
    extend_pod_le(&mut e.buf, v.own_pool);
    e.buf
}

fn decode_tcx(bytes: &[u8]) -> Result<Tcx, String> {
    let mut d = Dec::new(bytes);
    let ents: Vec<[u32; 4]> = d.pod_vec()?;
    let pool: Vec<u32> = d.pod_vec()?;
    d.finish("tcx")?;
    Ok(Tcx::from_frozen_tables(&ents, &pool))
}

pub(crate) fn encode_world(w: &World) -> Vec<u8> {
    let mut e = Enc::new(w.defs.len() * 48 + w.preds.len() * 17 + w.impls.len() * 29 + 1024);
    e.buf.reserve(4 + w.defs.len() * 16);
    e.slice(&w.defs, |e, d| {
        e.u32(d.kind);
        e.u32(d.parent);
        e.u32(d.name);
        e.u32(d.node);
    });
    e.pod_slice(&w.gen_total);
    e.pod_slice(&w.gen_own);
    e.pod_slice(&w.ty_of);
    e.bytes(&w.lang);
    e.pod_slice(&w.dflags);
    e.pod_slice(&w.pred_first);
    e.pod_slice(&w.pred_count);
    e.buf.reserve(4 + w.preds.len() * 17);
    e.slice(&w.preds, |e, p| {
        e.u32(p.kind);
        e.u32(p.tags);
        e.bool(p.neg);
        e.u32(p.a);
        e.u32(p.b);
    });
    e.buf.reserve(4 + w.impls.len() * 29);
    e.slice(&w.impls, |e, im| {
        e.u32(im.def);
        e.u32(im.trait_def);
        e.u32(im.self_ty);
        e.u32(im.flags);
        e.u32(im.simp);
        e.u32(im.tref);
        e.u32(im.node);
        e.bool(im.reservation);
    });
    e.pod_slice(&w.impl_krate);
    e.slice(&w.crate_deps, |e, row| e.pod_slice(row));
    e.pod_slice(&w.impl_trait);
    e.pod_slice(&w.tent);
    e.pod_slice(&w.tseg);
    e.pod_slice(&w.spec_parent);
    e.map_pair_u32(&w.assoc);
    e.map_u32_vec_u32(&w.fields);
    e.pod_slice(&w.lang_def.0);
    e.map_u32_vec_u32(&w.trait_fns);
    e.map_u32_vec_u32(&w.trait_tys);
    e.map_u32_vec_u32(&w.trait_params);
    e.slice(&w.envs, |e, env| {
        e.slice(env, |e, c| match *c {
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
        });
    });
    e.map_u32_u32(&w.env_of);
    e.map_u32_u32(&w.discr_ty);
    e.buf
}

pub(crate) fn decode_world(bytes: &[u8]) -> Result<World, String> {
    let mut d = Dec::new(bytes);
    let mut w = World::default();
    let n_defs = d.u32()? as usize;
    w.defs = d
        .take(n_defs.checked_mul(16).ok_or("CheckedPack: defs overflow")?)?
        .chunks_exact(16)
        .map(|c| DefInfo { kind: le_u32(c), parent: le_u32(&c[4..]), name: le_u32(&c[8..]), node: le_u32(&c[12..]) })
        .collect();
    w.gen_total = d.pod_vec()?;
    w.gen_own = d.pod_vec()?;
    w.ty_of = d.pod_vec()?;
    w.lang = d.bytes()?;
    w.dflags = d.pod_vec()?;
    w.pred_first = d.pod_vec()?;
    w.pred_count = d.pod_vec()?;
    let n_preds = d.u32()? as usize;
    w.preds = d
        .take(n_preds.checked_mul(17).ok_or("CheckedPack: preds overflow")?)?
        .chunks_exact(17)
        .map(|c| {
            Ok(Pred {
                kind: le_u32(c),
                tags: le_u32(&c[4..]),
                neg: Dec::parse_bool(c[8], "pred neg")?,
                a: le_u32(&c[9..]),
                b: le_u32(&c[13..]),
            })
        })
        .collect::<Result<_, String>>()?;
    let n_impls = d.u32()? as usize;
    w.impls = d
        .take(n_impls.checked_mul(29).ok_or("CheckedPack: impls overflow")?)?
        .chunks_exact(29)
        .map(|c| {
            Ok(ImplRec {
                def: le_u32(c),
                trait_def: le_u32(&c[4..]),
                self_ty: le_u32(&c[8..]),
                flags: le_u32(&c[12..]),
                simp: le_u32(&c[16..]),
                tref: le_u32(&c[20..]),
                node: le_u32(&c[24..]),
                reservation: Dec::parse_bool(c[28], "impl reservation")?,
            })
        })
        .collect::<Result<_, String>>()?;
    w.impl_krate = d.pod_vec()?;
    w.crate_deps = d.vec(|d| d.pod_vec())?;
    w.impl_trait = d.pod_vec()?;
    w.tent = d.pod_vec()?;
    w.tseg = d.pod_vec()?;
    w.spec_parent = d.pod_vec()?;
    w.assoc = d.map_pair_u32()?;
    w.fields = d.map_u32_vec_u32()?;
    let ld: Vec<u32> = d.pod_vec()?;
    let mut lang_arr = LangDefs::default();
    if ld.len() != lang_arr.0.len() {
        return Err(format!("CheckedPack: lang_def len mismatch ({} vs {})", ld.len(), lang_arr.0.len()));
    }
    lang_arr.0.copy_from_slice(&ld);
    w.lang_def = lang_arr;
    w.trait_fns = d.map_u32_vec_u32()?;
    w.trait_tys = d.map_u32_vec_u32()?;
    w.trait_params = d.map_u32_vec_u32()?;
    let envs = d.vec(|d| {
        d.vec(|d| match d.u8()? {
            0 => Ok(Clause::Trait { trait_def: d.u32()?, args: d.u32()? }),
            1 => Ok(Clause::Proj { item: d.u32()?, args: d.u32()?, term: d.u32()? }),
            t => Err(format!("CheckedPack: invalid Clause tag {t}")),
        })
    })?;
    let env_of = d.map_u32_u32()?;
    w.set_envs(envs, env_of);
    w.discr_ty = d.map_u32_u32()?;
    d.finish("world")?;
    Ok(w)
}

pub(crate) fn encode_facts(f: &Facts) -> Vec<u8> {
    let (parent, seg, text, hash) = f.paths.raw_parts();
    let mut e = Enc::new(parent.len() * 40 + text.len() + f.syms.len() * 16 + 1024);
    e.pod_slice(parent);
    e.u32_pair_slice(seg);
    e.bytes(text);
    e.pod_slice(hash);

    e.map_u32_vec_u32(&f.fields);
    e.map_u32_vec_u32(&f.variants);
    e.map_sorted(&f.discriminants, |e, k, &v| {
        e.u32(k);
        e.bool(v.is_some());
        if let Some(n) = v {
            e.buf.extend_from_slice(&n.to_le_bytes());
        }
    });
    e.bytes(&f.ctor);
    e.bool_slice(&f.has_self);
    e.map_u32_u32(&f.param_index);
    e.map_u32_vec_u32(&f.param_defs);
    e.map_u32_vec_u32(&f.const_params);
    e.map_u32_u32(&f.param_default);
    e.map_sorted(&f.lifetimes, |e, k, &v| {
        e.u32(k);
        e.u8(v);
    });
    e.map_u32_u32(&f.const_param_ty);
    e.map_u32_vec_u32(&f.inherent);
    e.map_u32_vec_pair(&f.methods_by_name);
    e.map_pair_vec_pair(&f.inherent_methods);
    e.map_u32_vec_u32(&f.scope_traits);
    e.pod_slice(&f.module_of);
    e.map_u32_u32(&f.field_vis);
    e.pod_slice(&f.krate);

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
    e.pod_slice(&f.gen_total);
    e.pod_slice(&f.parents);
    e.pod_slice(&f.names);
    e.u32(f.impl_sym);
    e.map_u32_vec_u32(&f.body_traits);
    e.map_u32_vec_pair(&f.block_traits);
    e.u32_pair_slice(&f.sig_consts);
    e.map_sorted(&f.unstable, |e, k, v| {
        e.u32(k);
        e.str(v);
    });
    e.map_u32_vec_u32(&f.legacy_const);
    e.slice(&f.crate_features, |e, feats| e.slice(feats, |e, s| e.str(s)));
    e.pod_slice(&f.crate_edition);
    e.map_sorted(&f.deleg, |e, k, dg| {
        e.u32(k);
        e.u32(dg.node);
        e.u32(dg.reuse);
        e.u32(dg.callee);
        e.pod_slice(&dg.args);
        e.bool(dg.method);
        e.bool(dg.target);
        e.bool(dg.glob);
        e.bool_slice(&dg.mapped);
        e.bool(dg.wrap);
        e.u32(dg.ctx);
        e.u32(dg.n_inputs);
        e.u32(dg.n_explicit);
        e.str(&dg.error);
    });
    e.map_u32_vec_u32(&f.own_idents);
    e.map_u32_vec_u32(&f.tait_definers);
    e.buf
}

fn decode_syms(d: &mut Dec<'_>) -> Result<Vec<String>, String> {
    let n_syms = d.u32()? as usize;
    let sym_lens: Vec<u32> = d.pod_vec()?;
    if sym_lens.len() != n_syms {
        return Err("CheckedPack: syms length table mismatch".into());
    }
    let blob_len = d.u32()? as usize;
    let sym_str = std::str::from_utf8(d.take(blob_len)?).map_err(|e| format!("CheckedPack: invalid syms utf8: {e}"))?;
    let mut syms = Vec::with_capacity(n_syms);
    let mut off = 0usize;
    for len in sym_lens {
        let end = off.checked_add(len as usize).ok_or("CheckedPack: syms offset overflow")?;
        syms.push(sym_str.get(off..end).ok_or("CheckedPack: syms slice out of bounds")?.to_owned());
        off = end;
    }
    Ok(syms)
}

pub(crate) fn decode_facts(bytes: &[u8]) -> Result<Facts, String> {
    let mut d = Dec::new(bytes);
    let facts = Facts {
        paths: DefPaths::from_raw_parts(d.pod_vec()?, d.u32_pair_vec()?, d.bytes()?, d.pod_vec()?),
        fields: d.map_u32_vec_u32()?,
        variants: d.map_u32_vec_u32()?,
        discriminants: d.map(|d| {
            let k = d.u32()?;
            let v = if d.bool()? { Some(i128::from_le_bytes(d.take(16)?.try_into().unwrap())) } else { None };
            Ok((k, v))
        })?,
        ctor: d.bytes()?,
        has_self: d.bool_vec()?,
        param_index: d.map_u32_u32()?,
        param_defs: d.map_u32_vec_u32()?,
        const_params: d.map_u32_vec_u32()?,
        param_default: d.map_u32_u32()?,
        lifetimes: d.map(|d| Ok((d.u32()?, d.u8()?)))?,
        const_param_ty: d.map_u32_u32()?,
        inherent: d.map_u32_vec_u32()?,
        methods_by_name: d.map_u32_vec_pair()?,
        inherent_methods: d.map_pair_vec_pair()?,
        scope_traits: d.map_u32_vec_u32()?,
        module_of: d.pod_vec()?,
        field_vis: d.map_u32_u32()?,
        krate: d.pod_vec()?,
        syms: decode_syms(&mut d)?,
        sym_static: d.u32()?,
        sym_anon: d.u32()?,
        gen_total: d.pod_vec()?,
        parents: d.pod_vec()?,
        names: d.pod_vec()?,
        impl_sym: d.u32()?,
        body_traits: d.map_u32_vec_u32()?,
        block_traits: d.map_u32_vec_pair()?,
        sig_consts: d.u32_pair_vec()?,
        unstable: d.map(|d| Ok((d.u32()?, d.str()?)))?,
        legacy_const: d.map_u32_vec_u32()?,
        crate_features: d.vec(|d| d.vec(|d| d.str()))?,
        crate_edition: d.pod_vec()?,
        deleg: d.map(|d| {
            Ok((
                d.u32()?,
                Deleg {
                    node: d.u32()?,
                    reuse: d.u32()?,
                    callee: d.u32()?,
                    args: d.pod_vec()?,
                    method: d.bool()?,
                    target: d.bool()?,
                    glob: d.bool()?,
                    mapped: d.bool_vec()?,
                    wrap: d.bool()?,
                    ctx: d.u32()?,
                    n_inputs: d.u32()?,
                    n_explicit: d.u32()?,
                    error: d.str()?,
                },
            ))
        })?,
        own_idents: d.map_u32_vec_u32()?,
        tait_definers: d.map_u32_vec_u32()?,
    };
    d.finish("facts")?;
    Ok(facts)
}

fn encode_body(e: &mut Enc, b: &Body) {
    e.u32(b.def);
    e.u32(b.ret_override);
    e.u32(b.sig_len);
    e.pod_slice(&b.kind);
    e.pod_slice(&b.flags);
    e.pod_slice(&b.payload);
    e.pod_slice(&b.size);
    e.pod_slice(&b.parent);
    e.pod_slice(&b.span);
    e.pod_slice(&b.tok);
    e.pod_slice(&b.res);
    e.pod_slice(&b.rest);
    e.bytes(&b.lit);
    e.pod_slice(&b.suffix);
    e.pod_slice(&b.litval);
    e.pod_slice(&b.alias);
    e.pod_slice(&b.old);
    e.u32(b.n_items);
    e.u32(b.n_unexpanded);
    e.bytes(&b.lits);
    e.pod_slice(&b.block_traits);
    e.slice(&b.fmt_reqs, |e, &(n, idx, code)| {
        e.u32(n);
        e.u16(idx);
        e.u8(code);
    });
    e.bool(b.wk);
}

fn decode_body(d: &mut Dec<'_>) -> Result<Body, String> {
    Ok(Body {
        def: d.u32()?,
        ret_override: d.u32()?,
        sig_len: d.u32()?,
        kind: d.pod_vec()?,
        flags: d.pod_vec()?,
        payload: d.pod_vec()?,
        size: d.pod_vec()?,
        parent: d.pod_vec()?,
        span: d.pod_vec()?,
        tok: d.pod_vec()?,
        res: d.pod_vec()?,
        rest: d.pod_vec()?,
        lit: d.bytes()?,
        suffix: d.pod_vec()?,
        litval: d.pod_vec()?,
        alias: d.pod_vec()?,
        old: d.pod_vec()?,
        n_items: d.u32()?,
        n_unexpanded: d.u32()?,
        lits: d.bytes()?,
        block_traits: d.pod_vec()?,
        fmt_reqs: d.vec(|d| Ok((d.u32()?, d.u16()?, d.u8()?)))?,
        wk: d.bool()?,
    })
}

fn encode_adj(e: &mut Enc, a: Adj) {
    e.u8(match a {
        Adj::NeverToAny => 0,
        Adj::Deref { overloaded: false } => 1,
        Adj::Deref { overloaded: true } => 2,
        Adj::Borrow { mutable: false } => 3,
        Adj::Borrow { mutable: true } => 4,
        Adj::Unsize => 5,
        Adj::Reify => 6,
        Adj::ClosureFnPtr => 7,
        Adj::MutToConst => 8,
    });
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
    e.pod_slice(&tb.ty);
    e.pod_slice(&tb.pexp);
    e.bytes(&tb.bm);
    e.map_sorted(&tb.callee, |e, k, (def, args)| {
        e.u32(k);
        e.u32(*def);
        e.pod_slice(args);
    });
    e.map_sorted(&tb.adj, |e, k, adjs| {
        e.u32(k);
        e.slice(adjs, |e, &a| encode_adj(e, a));
    });
    e.map_u32_u32(&tb.padj);
    e.map_u32_u32(&tb.pderef);
    e.map_u32_u32(&tb.coerce_to);
    e.slice(&tb.closures, |e, cl| {
        e.u32(cl.def);
        e.u32(cl.node);
        e.u8(cl.kind);
        e.slice(&cl.caps, |e, cap| {
            e.u32(cap.var);
            e.slice(&cap.projs, |e, pk| match *pk {
                PK::Deref => e.u8(0),
                PK::Field(f, v) => {
                    e.u8(1);
                    e.u32(f);
                    e.u32(v);
                }
                PK::Index => e.u8(2),
                PK::Subslice => e.u8(3),
            });
            e.u8(cap.kind);
            e.u32(cap.place_ty);
            e.u32(cap.field_ty);
        });
        e.u32(cl.ty);
        e.pod_slice(&cl.params);
        e.u32(cl.ret);
    });
    e.pod_slice(&tb.params);
    e.u32(tb.ret);
    match &tb.unsupported {
        None => e.u8(0),
        Some(s) => {
            e.u8(1);
            e.str(s);
        }
    }
    e.slice(&tb.errors, |e, err| {
        e.u8(err.kind);
        e.u32(err.node);
        e.str(&err.msg);
    });
}

fn decode_typed_body(d: &mut Dec<'_>) -> Result<TypedBody, String> {
    Ok(TypedBody {
        body: decode_body(d)?,
        def: d.u32()?,
        ty: d.pod_vec()?,
        pexp: d.pod_vec()?,
        bm: d.bytes()?,
        callee: d.map(|d| Ok((d.u32()?, (d.u32()?, d.pod_vec()?))))?,
        adj: d.map(|d| Ok((d.u32()?, d.vec(decode_adj)?)))?,
        padj: d.map_u32_u32()?,
        pderef: d.map_u32_u32()?,
        coerce_to: d.map_u32_u32()?,
        closures: d.vec(|d| {
            Ok(ClosT {
                def: d.u32()?,
                node: d.u32()?,
                kind: d.u8()?,
                caps: d.vec(|d| {
                    Ok(CapT {
                        var: d.u32()?,
                        projs: d.vec(|d| match d.u8()? {
                            0 => Ok(PK::Deref),
                            1 => Ok(PK::Field(d.u32()?, d.u32()?)),
                            2 => Ok(PK::Index),
                            3 => Ok(PK::Subslice),
                            x => Err(format!("CheckedPack: invalid PK tag {x}")),
                        })?,
                        kind: d.u8()?,
                        place_ty: d.u32()?,
                        field_ty: d.u32()?,
                    })
                })?,
                ty: d.u32()?,
                params: d.pod_vec()?,
                ret: d.u32()?,
            })
        })?,
        params: d.pod_vec()?,
        ret: d.u32()?,
        unsupported: match d.u8()? {
            0 => None,
            1 => Some(d.str()?),
            x => return Err(format!("CheckedPack: invalid Option tag {x}")),
        },
        errors: d.vec(|d| Ok(TypeErr { kind: d.u8()?, node: d.u32()?, msg: d.str()? }))?,
    })
}

fn intern_kind_name(name: &str) -> &'static str {
    concorde_syntax::ast::ALL.iter().find(|&&(n, _)| n == name).map_or("?", |&(n, _)| n)
}

fn encode_verdict(e: &mut Enc, v: &Verdict) {
    let (tag, s) = match v {
        Verdict::Clean => return e.u8(0),
        Verdict::Unsupported(s) => (1, s.as_str()),
        Verdict::TypeError(s) => (2, s.as_str()),
        Verdict::ErrorType(s) => (3, *s),
        Verdict::InferLeft(s) => (4, *s),
    };
    e.u8(tag);
    e.str(s);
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

pub(crate) fn encode_single_entry(ent: &CheckedEntry) -> Vec<u8> {
    encode_single_entry_ref(ent.def, &ent.verdict, &ent.typed)
}

pub(crate) fn encode_single_entry_ref(def: u32, verdict: &Verdict, typed: &TypedBody) -> Vec<u8> {
    let mut e = Enc::new(512);
    e.u32(def);
    encode_verdict(&mut e, verdict);
    encode_typed_body(&mut e, typed);
    e.buf
}

pub(crate) fn decode_single_entry(bytes: &[u8]) -> Result<CheckedEntry, String> {
    let mut d = Dec::new(bytes);
    let def = d.u32()?;
    let verdict = decode_verdict(&mut d)?;
    let typed = decode_typed_body(&mut d)?;
    d.finish("entry")?;
    Ok(CheckedEntry { def, verdict, typed })
}

fn encode_entries(entries: &[CheckedEntry]) -> Vec<u8> {
    let mut e = Enc::new(4 + entries.len() * 512);
    e.slice(entries, |e, ent| {
        e.u32(ent.def);
        encode_verdict(e, &ent.verdict);
        encode_typed_body(e, &ent.typed);
    });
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
    d.finish("entries")?;
    Ok((entries, by_def))
}

/// Deterministically encodes a `sig_consts` map (`(owner_def, header_node) -> Arc<TypedBody>`) sorted by key.
pub fn encode_sig_consts_blob(sig_consts: &FxMap<(u32, u32), Arc<TypedBody>>) -> Vec<u8> {
    let mut e = Enc::new(4 + sig_consts.len() * 256);
    e.map_sorted(sig_consts, |e, (owner, len), tb| {
        e.u32(owner);
        e.u32(len);
        encode_typed_body(e, tb);
    });
    e.buf
}

/// Decodes a `sig_consts` blob produced by [`encode_sig_consts_blob`].
pub fn decode_sig_consts_blob(bytes: &[u8]) -> Result<FxMap<(u32, u32), Arc<TypedBody>>, String> {
    let mut d = Dec::new(bytes);
    let n = d.u32()? as usize;
    let mut out = FxMap::default();
    out.reserve(n);
    for _ in 0..n {
        let owner = d.u32()?;
        let len = d.u32()?;
        let tb = decode_typed_body(&mut d)?;
        out.insert((owner, len), Arc::new(tb));
    }
    d.finish("sig_consts")?;
    Ok(out)
}

fn encode_sig_consts(sig_consts: &FxMap<(u32, u32), Arc<TypedBody>>) -> Vec<u8> {
    encode_sig_consts_blob(sig_consts)
}

fn decode_sig_consts(bytes: &[u8]) -> Result<Arc<FxMap<(u32, u32), Arc<TypedBody>>>, String> {
    decode_sig_consts_blob(bytes).map(Arc::new)
}

pub(super) fn encode_pack(pack: &CheckedPack) -> Vec<u8> {
    encode_pack_parts(
        &pack.target,
        &pack.crates,
        pack.prefix_defs,
        pack.next_closure_def,
        &pack.facts,
        &pack.world,
        &pack.tcx,
        &pack.entries,
        &pack.sig_consts,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_pack_parts(
    target: &str,
    crates: &[CrateStamp],
    prefix_defs: u32,
    next_closure_def: u32,
    facts: &Facts,
    world: &World,
    tcx: &Tcx,
    entries: &[CheckedEntry],
    sig_consts: &FxMap<(u32, u32), Arc<TypedBody>>,
) -> Vec<u8> {
    let (s_tcx, s_world, s_facts, s_entries, s_sig) = if world.defs.len() >= 4096 {
        std::thread::scope(|sc| {
            let h_tcx = sc.spawn(|| encode_tcx(tcx));
            let h_world = sc.spawn(|| encode_world(world));
            let h_facts = sc.spawn(|| encode_facts(facts));
            let s_entries = encode_entries(entries);
            let s_sig = encode_sig_consts(sig_consts);
            (h_tcx.join().unwrap(), h_world.join().unwrap(), h_facts.join().unwrap(), s_entries, s_sig)
        })
    } else {
        (
            encode_tcx(tcx),
            encode_world(world),
            encode_facts(facts),
            encode_entries(entries),
            encode_sig_consts(sig_consts),
        )
    };

    let header_est = 64 + target.len() + crates.len() * 32;
    let total = header_est + 20 + s_tcx.len() + s_world.len() + s_facts.len() + s_entries.len() + s_sig.len() + 8;
    let mut e = Enc::new(total);
    e.buf.extend_from_slice(&PACK_MAGIC);
    e.u32(PACK_VERSION);
    e.str(target);
    e.u32(prefix_defs);
    e.u32(next_closure_def);
    e.slice(crates, |e, c| {
        e.u32(c.krate);
        e.str(&c.name);
        e.u16(c.edition);
        e.u64(c.fingerprint);
    });
    for s in [&s_tcx, &s_world, &s_facts, &s_entries, &s_sig] {
        e.u32(s.len() as u32);
    }
    for s in [&s_tcx, &s_world, &s_facts, &s_entries, &s_sig] {
        e.buf.extend_from_slice(s);
    }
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
        let expected = le_u64(&bytes[payload_end..]);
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
    let crates = d.vec(|d| {
        Ok(CrateStamp {
            krate: d.u32()?,
            name: d.str()?,
            edition: d.u16()?,
            fingerprint: d.u64()?,
        })
    })?;
    let l_tcx = d.u32()? as usize;
    let l_world = d.u32()? as usize;
    let l_facts = d.u32()? as usize;
    let l_entries = d.u32()? as usize;
    let l_sig = d.u32()? as usize;
    let (b_tcx, b_world, b_facts, b_entries, b_sig) =
        (d.take(l_tcx)?, d.take(l_world)?, d.take(l_facts)?, d.take(l_entries)?, d.take(l_sig)?);
    if d.pos != payload_end {
        return Err(format!("CheckedPack: trailing garbage ({} unread bytes)", payload_end - d.pos));
    }

    let (tcx, world, facts, (entries, by_def), sig_consts) = if prefix_defs >= 4096 {
        std::thread::scope(|sc| {
            let h_tcx = sc.spawn(|| decode_tcx(b_tcx));
            let h_world = sc.spawn(|| decode_world(b_world));
            let h_facts = sc.spawn(|| decode_facts(b_facts));
            let r_entries = decode_entries(b_entries);
            let r_sig = decode_sig_consts(b_sig);
            Ok::<_, String>((
                h_tcx.join().unwrap()?,
                h_world.join().unwrap()?,
                h_facts.join().unwrap()?,
                r_entries?,
                r_sig?,
            ))
        })?
    } else {
        (
            decode_tcx(b_tcx)?,
            decode_world(b_world)?,
            decode_facts(b_facts)?,
            decode_entries(b_entries)?,
            decode_sig_consts(b_sig)?,
        )
    };

    let n_defs = world.defs.len() as u32;
    let mut next_closure_def = next_closure_def;
    for tb in sig_consts.values() {
        for cl in &tb.closures {
            if cl.def != crate::ast::NONE && cl.def >= next_closure_def {
                next_closure_def = cl.def + 1;
            }
        }
    }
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
        sig_consts,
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
