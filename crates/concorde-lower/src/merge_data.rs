//! The merged module's data, laid out by what each item is rather than by which shard made it (`merge.rs`).
//!
//! Every byte a shard adds to its rodata or data image belongs to an item it logged when it made it (`Cx::items`):
//! a byte string in rodata (`Cx::rodata`), an immutable data item (a `Location`, a vtable), a static's room (with its
//! value and the memory that value owns, `Cx::static_value`), or a promoted constant's room (written by the function
//! that made it). Shards make their own copies of what they share,
//! so the merge keeps one of each: rodata strings and immutable items by content (their relocations' targets in merged
//! terms), statics by def, promoted constants by the function that made them and their place in it. Each kind is laid
//! out after the base in a fixed order (strings by a hash of their bytes, then their bytes; statics by def; immutable
//! items by a hash of their content, then their content; promoted constants by function, then place), so the images do
//! not depend on which shard made what. Imports are merged by name, new ones in name order. Relocations follow their
//! items, in offset order.

use crate::merge::{Appendix, Base, Shift};
use concorde_codegen::ir::{FuncId, ModuleBuf, Reloc, RelocTarget};
use concorde_ty::solve_cpu::tcx::FxMap;
use std::cmp::Ordering;

/// An item a shard added to its rodata (`ik::RO`) or data image: where, how long, its alignment and what it is
/// (`who`: the def of a static, the shard's id of the function that made a promoted constant).
#[derive(Clone, Copy, Debug)]
pub struct Item {
    pub off: u32,
    pub len: u32,
    pub align: u32,
    pub kind: u8,
    pub who: u32,
}

/// Item kinds (low 7 bits) + immutability flag (bit 7).
pub mod ik {
    /// A byte string in rodata.
    pub const RO: u8 = 0;
    /// An immutable data item (a `Location`, a vtable): kept once per content.
    pub const CONTENT: u8 = 1;
    /// A static's room (`who` = its def).
    pub const STATIC: u8 = 2;
    /// A promoted constant's room (`who` = the function that made it).
    pub const OWNED: u8 = 3;
    /// Mask for the item kind (strips [`IMMUT`]).
    pub const KIND_MASK: u8 = 0x7F;
    /// Rust-guaranteed immutable data item (compile-time non-`mut` `Freeze` static or immutable const/vtable).
    pub const IMMUT: u8 = 0x80;
}

/// One shard's items of one image: shard offset, length and merged offset of each (by shard offset).
pub type Spots = Vec<(u32, u32, u32)>;

/// Where one shard's items went, per image.
#[derive(Default)]
pub struct Maps {
    ro: Spots,
    data: Spots,
}

/// The merged offset of shard offset `o` in an image whose base part is `base` bytes (`u32::MAX`: in no item).
fn find(items: &[(u32, u32, u32)], base: usize, o: u32) -> u32 {
    if (o as usize) < base {
        return o;
    }
    let i = items.partition_point(|it| it.0 <= o);
    match i.checked_sub(1).map(|i| items[i]) {
        Some((off, len, to)) if o < off + len => to + (o - off),
        _ => u32::MAX,
    }
}

impl Maps {
    pub fn ro(&self, base: &Base, o: u32) -> u32 { find(&self.ro, base.rodata, o) }
    pub fn data(&self, base: &Base, o: u32) -> u32 { find(&self.data, base.data, o) }
    pub(crate) fn ro_spots(&self) -> &[(u32, u32, u32)] { &self.ro }
    pub(crate) fn data_spots(&self) -> &[(u32, u32, u32)] { &self.data }
}

fn align_pad(buf: &mut Vec<u8>, align: u32) {
    let a = align.max(1) as usize;
    let rem = buf.len() % a;
    if rem != 0 {
        buf.resize(buf.len() + (a - rem), 0);
    }
}

/// A relocation target in merged terms: kind (0 function, 1 rodata, 2 data), id or offset.
type Target = (u8, u32);

fn untarget((k, x): Target) -> RelocTarget {
    match k {
        0 => RelocTarget::Func(FuncId(x)),
        1 => RelocTarget::Rodata(x),
        _ => RelocTarget::Data(x),
    }
}

type Rel = (u32, Target, u32);
const NEW: u8 = 3;
type Content<'a> = (u32, &'a [u8], &'a [Rel]);

#[derive(Clone, Copy)]
struct Pre<K>(u64, K);
impl<K: PartialEq> PartialEq for Pre<K> {
    fn eq(&self, o: &Self) -> bool { self.0 == o.0 && self.1 == o.1 }
}
impl<K: Eq> Eq for Pre<K> {}
impl<K> std::hash::Hash for Pre<K> {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) { h.write_u64(self.0) }
}

/// What the merge needs of a shard's items, worked out on the shard's thread (`prepare`): per item, a hash of what it
/// is that is the same on every run and in every shard (a string's bytes; a data item's bytes and the places, kinds and
/// addends of its relocations) and its relocations (a range of `relocs`, the shard's relocations past the base by
/// place).
#[derive(Default)]
pub struct Prep {
    hash: Vec<u64>,
    rels: Vec<(u32, u32)>,
    relocs: Vec<Reloc>,
    n_ro: usize,
}

/// `Prep` for the items `items` of the shard module `m`.
pub fn prepare(m: &ModuleBuf, base: &Base, items: &[Item]) -> Result<Prep, String> {
    use std::hash::{BuildHasher, Hash, Hasher};
    let mut relocs = m.relocs[base.relocs..].to_vec();
    if !relocs.is_sorted_by_key(|r| r.at) {
        relocs.sort_by_key(|r| r.at);
    }
    let (mut hash, mut rels) = (Vec::with_capacity(items.len()), Vec::with_capacity(items.len()));
    let (mut k, mut last, mut n_ro) = (0, 0, 0usize);
    for it in items {
        let kind = it.kind & ik::KIND_MASK;
        let mut h = std::hash::BuildHasherDefault::<concorde_ty::solve_cpu::tcx::Fx>::default().build_hasher();
        kind.hash(&mut h);
        it.align.hash(&mut h);
        let img = if kind == ik::RO {
            n_ro += 1;
            &m.rodata
        } else {
            &m.data
        };
        let bytes =
            img.get(it.off as usize..(it.off + it.len) as usize).ok_or("lowering shards: an item out of its image")?;
        bytes.hash(&mut h);
        let lo = k;
        if kind != ik::RO {
            if it.off < last {
                return Err("lowering shards: a shard's data items are out of order".into());
            }
            last = it.off + it.len;
            if relocs.get(k).is_some_and(|r| r.at < it.off) {
                return Err("lowering shards: a relocation outside every data item".into());
            }
            while relocs.get(k).is_some_and(|r| r.at < it.off + it.len) {
                let r = &relocs[k];
                let kind = match r.target {
                    RelocTarget::Func(_) => 0u8,
                    RelocTarget::Rodata(_) => 1,
                    RelocTarget::Data(_) => 2,
                };
                (r.at - it.off, kind, r.addend).hash(&mut h);
                k += 1;
            }
        }
        hash.push(h.finish());
        rels.push((lo as u32, k as u32));
    }
    if k != relocs.len() {
        return Err("lowering shards: a relocation outside every data item".into());
    }
    Ok(Prep { hash, rels, relocs, n_ro })
}

/// The shards' rodata strings laid out after the base in `out` (which holds the base), one copy of each; returns, per
/// shard, its strings' offsets, lengths and merged offsets. Needs nothing of the functions' layout.
pub fn rodata(out: &mut ModuleBuf, shards: &[Appendix]) -> Result<Vec<Spots>, String> {
    let n: usize = shards.iter().map(|sh| sh.prep.n_ro).sum();
    let mut ids: FxMap<Pre<(u32, &[u8])>, u32> = FxMap::with_capacity_and_hasher(n, Default::default());
    let mut uniq: Vec<(u64, u32, &[u8])> = Vec::with_capacity(n / 2 + 64);
    let mut of: Vec<Vec<u32>> = Vec::with_capacity(shards.len());
    for sh in shards {
        let mut v = Vec::with_capacity(sh.prep.n_ro);
        for (it, &h) in sh.items.iter().zip(&sh.prep.hash).filter(|(it, _)| (it.kind & ik::KIND_MASK) == ik::RO) {
            let bytes = &sh.m.rodata[it.off as usize..(it.off + it.len) as usize];
            let next = uniq.len() as u32;
            let id = *ids.entry(Pre(h, (it.align, bytes))).or_insert_with(|| {
                uniq.push((h, it.align, bytes));
                next
            });
            v.push(id);
        }
        of.push(v);
    }
    // Sort inline `(hash, idx)` tuples so comparisons stay in L1 cache and only dereference `uniq` on rare hash ties.
    let mut order: Vec<(u64, u32)> = uniq.iter().enumerate().map(|(i, &(h, _, _))| (h, i as u32)).collect();
    order.sort_unstable_by(|&(ha, a), &(hb, b)| {
        ha.cmp(&hb).then_with(|| {
            let (_, aa, ba) = uniq[a as usize];
            let (_, ab, bb) = uniq[b as usize];
            aa.cmp(&ab).then_with(|| ba.cmp(bb))
        })
    });
    let est_bytes: usize = uniq.iter().map(|&(_, a, b)| b.len() + a.max(1) as usize - 1).sum();
    out.rodata.reserve(est_bytes);
    out.rodata_items.reserve(order.len());
    let mut at = vec![0u32; uniq.len()];
    for &(_, u) in &order {
        let (_, align, bytes) = uniq[u as usize];
        at[u as usize] = out.add_rodata(bytes, align as usize);
    }
    Ok(shards
        .iter()
        .zip(&of)
        .map(|(sh, ids)| {
            let mut v: Spots = sh
                .items
                .iter()
                .filter(|it| (it.kind & ik::KIND_MASK) == ik::RO)
                .zip(ids)
                .map(|(it, &u)| (it.off, it.len, at[u as usize]))
                .collect();
            if !v.is_sorted_by_key(|x| x.0) {
                v.sort_unstable_by_key(|x| x.0);
            }
            v
        })
        .collect())
}

/// One of the distinct data items: its kind (0 static, 1 immutable, 2 promoted constant), the key it is ordered by
/// (def; content hash; merged function and place), and the shard and index of the copy placed.
struct Uniq {
    kind: u8,
    key: (u64, u32),
    at: (u32, u32),
}

/// Sorts, deduplicates, and drops any data offset `at` that maps to two or more distinct trait methods (rare
/// content-deduplicated vtable collision), guaranteeing each remaining `(at, meth)` is uniquely attributable for VFE.
pub(crate) fn finalize_vtable_method_relocs(v: &mut Vec<(u32, u32)>) {
    if v.len() <= 1 {
        return;
    }
    if !v.is_sorted() {
        v.sort_unstable();
    }
    v.dedup();
    let mut w = 0usize;
    let mut i = 0usize;
    while i < v.len() {
        let at = v[i].0;
        let mut j = i + 1;
        while j < v.len() && v[j].0 == at {
            j += 1;
        }
        if j == i + 1 {
            v[w] = v[i];
            w += 1;
        }
        i = j;
    }
    v.truncate(w);
}

/// Lays out the shards' data and relocations after the base in `data` and `relocs` (which hold the base's), and lists
/// the items placed in `items` (`ModuleBuf::data_items`); `ro` is where each shard's rodata strings went (`rodata`).
/// Translates shard `vtable_method_relocs` into merged data offsets (`vtable_method_relocs`).
/// Returns where each shard's items went and the merged offset of each static the shards gave room to.
#[allow(clippy::too_many_arguments)]
pub fn layout(
    data: &mut Vec<u8>,
    relocs: &mut Vec<Reloc>,
    items: &mut Vec<(u32, u32)>,
    immut_items: &mut Vec<(u32, u32)>,
    pinned_items: &mut Vec<(u32, u32)>,
    vtable_method_relocs: &mut Vec<(u32, u32)>,
    vtable_method_sigs: &mut Vec<(u32, u32, u64)>,
    base: &Base,
    shards: &[Appendix],
    shifts: &[Shift],
    ro: Vec<Spots>,
) -> Result<(Vec<Maps>, FxMap<u32, u32>), String> {
    let mut maps: Vec<Maps> = ro.into_iter().map(|ro| Maps { ro, ..Default::default() }).collect();
    let span = concorde_cpu::trace::span("data layout: items, relocations in merged terms");
    // Each shard's data items (with their hash and relocations) and the relocations in merged terms.
    type Ditem = (Item, u64, (u32, u32));
    let translate_shard = |sh_items: &[Item],
                           sh_hash: &[u64],
                           sh_rels: &[(u32, u32)],
                           sh_relocs: &[Reloc],
                           sf: &Shift,
                           mp: &Maps|
     -> Result<(Vec<Ditem>, Vec<Rel>), String> {
        let items: Vec<Ditem> = sh_items
            .iter()
            .zip(sh_hash)
            .zip(sh_rels)
            .filter(|((it, _), _)| (it.kind & ik::KIND_MASK) != ik::RO)
            .map(|((it, &h), &r)| (*it, h, r))
            .collect();
        let mut rel: Vec<Rel> = Vec::with_capacity(sh_relocs.len());
        for (it, _, (lo, hi)) in &items {
            for r in &sh_relocs[*lo as usize..*hi as usize] {
                let mut addend = r.addend;
                let t = match r.target {
                    RelocTarget::Func(f) => (0, sf.func(f.0)),
                    RelocTarget::Rodata(o) => (1, mp.ro(base, o)),
                    RelocTarget::Data(o) if (o as usize) < base.data => (2, o),
                    // Another new item of this shard (a vtable's supertrait vptr): `(NEW, its index)`, the place in it
                    // in the addend; placed after its target (`layout`'s later layers).
                    RelocTarget::Data(o) => {
                        let j = items.partition_point(|x| x.0.off <= o).wrapping_sub(1);
                        match items.get(j) {
                            Some(x) if o < x.0.off + x.0.len => {
                                addend += o - x.0.off;
                                (NEW, j as u32)
                            }
                            _ => (2, u32::MAX),
                        }
                    }
                };
                if t.1 == u32::MAX {
                    return Err("lowering shards: a relocation's target is in no item".into());
                }
                rel.push((r.at - it.off, t, addend));
            }
        }
        Ok((items, rel))
    };
    let total_relocs: usize = shards.iter().map(|sh| sh.prep.relocs.len()).sum();
    let dsets: Vec<(Vec<Ditem>, Vec<Rel>)> = if shards.len() >= 2 && total_relocs >= 2048 {
        let inputs: Vec<_> = shards
            .iter()
            .zip(shifts)
            .zip(&maps)
            .map(|((sh, sf), mp)| (&sh.items[..], &sh.prep.hash[..], &sh.prep.rels[..], &sh.prep.relocs[..], sf, mp))
            .collect();
        let slots: Vec<std::sync::Mutex<Option<Result<(Vec<Ditem>, Vec<Rel>), String>>>> =
            (0..inputs.len()).map(|_| std::sync::Mutex::new(None)).collect();
        concorde_cpu::shared_pool().for_each_claimed(inputs.len(), 1, |s| {
            let (sh_items, sh_hash, sh_rels, sh_relocs, sf, mp) = inputs[s];
            let res = translate_shard(sh_items, sh_hash, sh_rels, sh_relocs, sf, mp);
            *slots[s].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
        });
        let mut out = Vec::with_capacity(inputs.len());
        for slot in slots {
            out.push(slot.into_inner().unwrap_or_else(|e| e.into_inner()).unwrap()?);
        }
        out
    } else {
        let mut out = Vec::with_capacity(shards.len());
        for ((sh, sf), mp) in shards.iter().zip(shifts).zip(&maps) {
            out.push(translate_shard(&sh.items, &sh.prep.hash, &sh.prep.rels, &sh.prep.relocs, sf, mp)?);
        }
        out
    };
    drop(span);
    let span = concorde_cpu::trace::span("data layout: one of each");
    let bytes_of = |s: usize, it: &Item| &shards[s].m.data[it.off as usize..(it.off + it.len) as usize];
    // (The data items' relocations are consecutive and in item order: `rel` starts at the first one's.)
    let rels_of = |s: usize, r: (u32, u32)| {
        let lo = dsets[s].0.first().map_or(0, |x| x.2.0);
        &dsets[s].1[(r.0 - lo) as usize..(r.1 - lo) as usize]
    };
    // One of each: statics by def, immutable items by content, promoted constants (each its own).
    let n: usize = dsets.iter().map(|d| d.0.len()).sum();
    let mut uniq: Vec<Uniq> = Vec::with_capacity(n / 2 + 64);
    let mut uniq_immut: Vec<bool> = Vec::with_capacity(n / 2 + 64);
    let mut static_ids: FxMap<u32, u32> = FxMap::default();
    let mut content_ids: FxMap<Pre<Content>, u32> = FxMap::with_capacity_and_hasher(n / 2 + 64, Default::default());
    let mut ids: Vec<Vec<u32>> = Vec::with_capacity(dsets.len());
    // Immutable items that point at other new ones, placed after the rest (`NEW` targets).
    let mut later: Vec<(u32, u32)> = vec![];
    let mut place: FxMap<u32, u32> = FxMap::default();
    for (s, (items, _)) in dsets.iter().enumerate() {
        let mut v = Vec::with_capacity(items.len());
        place.clear();
        for (i, &(it, h, r)) in items.iter().enumerate() {
            let kind = it.kind & ik::KIND_MASK;
            let is_immut = (it.kind & ik::IMMUT) != 0;
            let next = uniq.len() as u32;
            let at = (s as u32, i as u32);
            let rels = rels_of(s, r);
            // (A static is placed by def; its relocations to new items are written once every item is placed.)
            if kind != ik::STATIC && rels.iter().any(|x| x.1.0 == NEW) {
                if kind != ik::CONTENT {
                    return Err("lowering shards: a mutable data item points at a new one".into());
                }
                later.push(at);
                v.push(u32::MAX);
                continue;
            }
            let id = match kind {
                ik::STATIC => *static_ids.entry(it.who).or_insert_with(|| {
                    uniq.push(Uniq { kind: 0, key: (it.who as u64, 0), at });
                    uniq_immut.push(is_immut);
                    next
                }),
                ik::CONTENT => {
                    let k = Pre(h, (it.align, bytes_of(s, &it), rels));
                    *content_ids.entry(k).or_insert_with(|| {
                        uniq.push(Uniq { kind: 1, key: (h, 0), at });
                        uniq_immut.push(is_immut);
                        next
                    })
                }
                ik::OWNED => {
                    let p = place.entry(it.who).or_default();
                    uniq.push(Uniq { kind: 2, key: (shifts[s].func(it.who) as u64, *p), at });
                    uniq_immut.push(false);
                    *p += 1;
                    next
                }
                _ => return Err("lowering shards: an unknown data item".into()),
            };
            uniq_immut[id as usize] &= is_immut;
            v.push(id);
        }
        ids.push(v);
    }
    let content = |u: &Uniq| {
        let (s, i) = (u.at.0 as usize, u.at.1 as usize);
        let (it, _, r) = &dsets[s].0[i];
        (bytes_of(s, it), it.align, rels_of(s, *r))
    };
    drop(span);
    let span = concorde_cpu::trace::span("data layout: order");
    // Sort inline `(kind, key0, key1, idx)` tuples so comparisons stay in L1 cache instead of chasing `uniq[a]`/`uniq[b]`.
    let mut order: Vec<(u8, u64, u32, u32)> =
        uniq.iter().enumerate().map(|(i, u)| (u.kind, u.key.0, u.key.1, i as u32)).collect();
    order.sort_unstable_by(|a, b| {
        a.0.cmp(&b.0)
            .then(a.1.cmp(&b.1))
            .then(a.2.cmp(&b.2))
            .then_with(|| if a.0 == 1 { content(&uniq[a.3 as usize]).cmp(&content(&uniq[b.3 as usize])) } else { Ordering::Equal })
    });
    if order.windows(2).any(|w| w[0].0 == 2 && w[1].0 == 2 && w[0].1 == w[1].1 && w[0].2 == w[1].2) {
        return Err("lowering shards: two shards made the same promoted constant".into());
    }
    drop(span);
    let span = concorde_cpu::trace::span("data layout: place");
    // Placed in that order, each with its relocations (a static's to new items later: `pending`).
    let mut off = vec![0u32; uniq.len()];
    let (est_bytes, est_rels): (usize, usize) = uniq.iter().fold((0usize, 0usize), |(b, r), x| {
        let (it, _, rr) = &dsets[x.at.0 as usize].0[x.at.1 as usize];
        (b + it.len as usize + 8, r + (rr.1 - rr.0) as usize)
    });
    data.reserve(est_bytes);
    items.reserve(uniq.len() + later.len());
    let mut new_relocs: Vec<Reloc> = Vec::with_capacity(est_rels);
    let mut pending: Vec<(u32, usize, u32, u32)> = vec![];
    let mut statics: FxMap<u32, u32> = FxMap::with_capacity_and_hasher(static_ids.len(), Default::default());
    for &(_, _, _, u) in &order {
        let x = &uniq[u as usize];
        let (s, i) = (x.at.0 as usize, x.at.1 as usize);
        let (it, _, r) = &dsets[s].0[i];
        align_pad(data, it.align);
        let o = data.len() as u32;
        data.extend_from_slice(bytes_of(s, it));
        items.push((o, it.len));
        if uniq_immut[u as usize] {
            immut_items.push((o, it.len));
        }
        for &(r, t, a) in rels_of(s, *r) {
            if t.0 == NEW {
                pending.push((o + r, s, t.1, a));
            } else {
                new_relocs.push(Reloc { at: o + r, target: untarget(t), addend: a });
            }
        }
        if x.kind == 0 {
            statics.insert(x.key.0 as u32, o);
            pinned_items.push((o, it.len));
        }
        off[u as usize] = o;
    }
    drop(span);
    let _span = concorde_cpu::trace::span("data layout: layers, maps");
    // The items that point at new ones, in layers: each once its targets are placed, one copy per content (targets in
    // merged terms), in the order of their hashes and contents, after the items before.
    while !later.is_empty() {
        type Items = Vec<(u32, u32)>;
        let (ready, rest): (Items, Items) = later.iter().partition(|&&(s, i)| {
            let r = dsets[s as usize].0[i as usize].2;
            rels_of(s as usize, r).iter().all(|x| x.1.0 != NEW || ids[s as usize][x.1.1 as usize] != u32::MAX)
        });
        if ready.is_empty() {
            return Err("lowering shards: data items point at each other".into());
        }
        type Key<'a> = (u64, &'a [u8], u32, Vec<Rel>);
        let mut keys: Vec<Key> = Vec::with_capacity(ready.len());
        let mut key_immut: Vec<bool> = Vec::with_capacity(ready.len());
        let mut kid: FxMap<u64, Vec<u32>> = FxMap::with_capacity_and_hasher(ready.len(), Default::default());
        let mut of = Vec::with_capacity(ready.len());
        for &(s, i) in &ready {
            let (it, h, r) = &dsets[s as usize].0[i as usize];
            let is_immut = (it.kind & ik::IMMUT) != 0;
            let mut kh = *h;
            let rels: Vec<Rel> =
                rels_of(s as usize, *r)
                    .iter()
                    .map(|&(at, t, a)| {
                        let resolved = if t.0 == NEW {
                            (at, (2, off[ids[s as usize][t.1 as usize] as usize]), a)
                        } else {
                            (at, t, a)
                        };
                        kh = (kh.rotate_left(5) ^ (resolved.1.1 as u64)).wrapping_mul(0x517cc1b727220a95);
                        resolved
                    })
                    .collect();
            let k = (*h, bytes_of(s as usize, it), it.align, rels);
            let bucket = kid.entry(kh).or_default();
            let id = if let Some(&id) = bucket.iter().find(|&&id| keys[id as usize] == k) {
                key_immut[id as usize] &= is_immut;
                id
            } else {
                let next = keys.len() as u32;
                bucket.push(next);
                keys.push(k);
                key_immut.push(is_immut);
                next
            };
            of.push(id);
        }
        let mut korder: Vec<u32> = (0..keys.len() as u32).collect();
        korder.sort_unstable_by(|&a, &b| keys[a as usize].cmp(&keys[b as usize]));
        let mut kat = vec![0u32; keys.len()];
        for &k in &korder {
            let (_, bytes, align, rels) = &keys[k as usize];
            align_pad(data, *align);
            let o = data.len() as u32;
            data.extend_from_slice(bytes);
            items.push((o, bytes.len() as u32));
            if key_immut[k as usize] {
                immut_items.push((o, bytes.len() as u32));
            }
            for &(r, t, a) in rels {
                new_relocs.push(Reloc { at: o + r, target: untarget(t), addend: a });
            }
            kat[k as usize] = off.len() as u32;
            off.push(o);
        }
        for (&(s, i), &k) in ready.iter().zip(&of) {
            ids[s as usize][i as usize] = kat[k as usize];
        }
        later = rest;
    }
    // A static's value pointing at new items (its own memory, which follows it in its item; immutable data placed by
    // content; other statics: `Cx::static_value`).
    for (at, s, j, a) in pending {
        let u = ids[s][j as usize];
        if u == u32::MAX {
            return Err("lowering shards: a static points at an item that was not placed".into());
        }
        new_relocs.push(Reloc { at, target: RelocTarget::Data(off[u as usize]), addend: a });
    }
    for ((mp, (its, _)), v) in maps.iter_mut().zip(&dsets).zip(&ids) {
        mp.data = its.iter().zip(v).map(|(it, &u)| (it.0.off, it.0.len, off[u as usize])).collect();
    }
    for (sh, mp) in shards.iter().zip(&maps) {
        for &(shard_at, meth) in &sh.m.vtable_method_relocs {
            let at = mp.data(base, shard_at);
            if at != u32::MAX {
                vtable_method_relocs.push((at, meth));
            }
        }
        for &(shard_at, meth, sig_hash) in &sh.m.vtable_method_sigs {
            if shard_at == u32::MAX {
                vtable_method_sigs.push((u32::MAX, meth, sig_hash));
            } else {
                let at = mp.data(base, shard_at);
                if at != u32::MAX {
                    vtable_method_sigs.push((at, meth, sig_hash));
                }
            }
        }
    }
    finalize_vtable_method_relocs(vtable_method_relocs);
    if !vtable_method_sigs.is_empty() {
        vtable_method_sigs.sort_unstable();
        vtable_method_sigs.dedup();
    }
    if !new_relocs.is_sorted_by_key(|r| r.at) {
        new_relocs.sort_unstable_by_key(|r| r.at);
    }
    relocs.extend(new_relocs);
    Ok((maps, statics))
}

/// The shards' imports merged by name into `imports` (the base's), new ones in name order; returns the merged id of
/// each shard's imports.
pub fn imports(imports: &mut Vec<String>, base: &Base, shards: &[Appendix]) -> Vec<Vec<u32>> {
    let mut names: Vec<&str> =
        shards.iter().flat_map(|sh| sh.m.imports[base.imports..].iter().map(|s| s.as_str())).collect();
    names.sort_unstable();
    names.dedup();
    let known: FxMap<&str, u32> = imports.iter().enumerate().map(|(i, n)| (n.as_str(), i as u32)).collect();
    let mut ids: FxMap<&str, u32> = FxMap::default();
    let mut added = vec![];
    for n in names {
        let id = match known.get(n) {
            Some(&i) => i,
            None => {
                added.push(n.to_string());
                (imports.len() + added.len() - 1) as u32
            }
        };
        ids.insert(n, id);
    }
    let maps = shards
        .iter()
        .map(|sh| {
            sh.m.imports
                .iter()
                .enumerate()
                .map(|(i, n)| if i < base.imports { i as u32 } else { ids[n.as_str()] })
                .collect()
        })
        .collect();
    imports.extend(added);
    maps
}

#[cfg(test)]
mod tests {
    use super::{Item, finalize_vtable_method_relocs, ik, prepare, rodata};
    use crate::merge::{Appendix, Base};
    use concorde_codegen::ir::{Caps, ModuleBuf};
    use concorde_gpu::MetalContext;

    #[test]
    fn finalize_vtable_method_relocs_dedups_and_drops_collided_offsets() {
        let mut v = vec![(48, 4), (16, 1), (32, 3), (16, 1), (32, 2), (64, 5)];
        finalize_vtable_method_relocs(&mut v);
        assert_eq!(v, vec![(16, 1), (48, 4), (64, 5)]);
    }

    #[test]
    fn rodata_merge_preserves_alignment_and_records_rodata_items() {
        let ctx = MetalContext::host_only();
        let caps = Caps { ops: 16, funcs: 4, blocks: 4 };
        let mut out = ModuleBuf::new(&ctx, caps).unwrap();
        // Base starts with an unaligned 3-byte string literal.
        let base_str = out.add_rodata(b"abc", 1);
        assert_eq!(base_str, 0);
        let base = Base::of(&out);

        let mut layout_bytes = Vec::new();
        layout_bytes.extend_from_slice(&8u64.to_le_bytes()); // align = 8
        layout_bytes.extend_from_slice(&56u64.to_le_bytes()); // size = 56
        let simd_bytes = [0x5Au8; 16];

        // Shard 0 adds `const LAYOUT` (align 8) + 16B SIMD const (align 16).
        let mut m0 = ModuleBuf::new(&ctx, caps).unwrap();
        m0.rodata = out.rodata.clone();
        let o0_lay = m0.add_rodata(&layout_bytes, 8);
        let o0_simd = m0.add_rodata(&simd_bytes, 16);
        let items0 = vec![
            Item { off: o0_lay, len: 16, align: 8, kind: ik::RO, who: 0 },
            Item { off: o0_simd, len: 16, align: 16, kind: ik::RO, who: 0 },
        ];
        let prep0 = prepare(&m0, &base, &items0).unwrap();

        // Shard 1 independently adds the same `const LAYOUT` (align 8).
        let mut m1 = ModuleBuf::new(&ctx, caps).unwrap();
        m1.rodata = out.rodata.clone();
        let o1_lay = m1.add_rodata(&layout_bytes, 8);
        let items1 = vec![Item { off: o1_lay, len: 16, align: 8, kind: ik::RO, who: 0 }];
        let prep1 = prepare(&m1, &base, &items1).unwrap();

        let apps = vec![
            Appendix { m: m0, funcs: vec![], decl: vec![], items: items0, prep: prep0 },
            Appendix { m: m1, funcs: vec![], decl: vec![], items: items1, prep: prep1 },
        ];
        let spots = rodata(&mut out, &apps).unwrap();
        let merged_lay0 = spots[0][0].2;
        let merged_simd = spots[0][1].2;
        let merged_lay1 = spots[1][0].2;

        // Deduplicated across shards and strictly aligned!
        assert_eq!(merged_lay0, merged_lay1);
        assert_eq!(merged_lay0 % 8, 0);
        assert_eq!(merged_simd % 16, 0);
        assert_eq!(&out.rodata[merged_lay0 as usize..merged_lay0 as usize + 16], layout_bytes.as_slice());
        assert_eq!(&out.rodata[merged_simd as usize..merged_simd as usize + 16], &simd_bytes);
        // `out.rodata_items` covers every item (base + merged shards) in sorted order with exact `align_log2`.
        assert_eq!(out.rodata_items.len(), 3);
        assert_eq!(out.rodata_items.last().map(|&(o, l, _)| (o + l) as usize), Some(out.rodata.len()));
        assert!(out.rodata_items.contains(&(merged_lay0, 16, 3)));
        assert!(out.rodata_items.contains(&(merged_simd, 16, 4)));
    }

    #[test]
    fn wave98_immut_data_items_tracks_freeze_statics_and_intersects_across_shards() {
        use crate::merge::{Appendix, Base, Shift};
        use concorde_codegen::ir::{Caps, ModuleBuf, RelocTarget};
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let caps = Caps { ops: 8, funcs: 4, blocks: 4 };
        let mut out = ModuleBuf::new(&ctx, caps).unwrap();
        let base_fid = out.declare_func();
        let base = Base::of(&out);

        // Shard 0:
        // - static def 10 (`LocalKey<T>`): compile-time Freeze (`ik::STATIC | ik::IMMUT`), carries a `Reloc::Func`
        // - static def 11 (disputed): `ik::STATIC | ik::IMMUT` in shard 0, mutable in shard 1 -> must NOT be immut!
        // - vtable content (`ik::CONTENT | ik::IMMUT`)
        // - promoted mutable (`ik::OWNED`) -> never immut
        let mut m0 = ModuleBuf::new(&ctx, caps).unwrap();
        let _ = m0.declare_func();
        let o0_lk = m0.add_data(&[0u8; 8], 16);
        m0.add_reloc(o0_lk, RelocTarget::Func(base_fid), 0);
        let o0_disp = m0.add_data(&[1u8; 8], 16);
        let o0_vt = m0.add_data(&[2u8; 24], 8);
        let o0_own = m0.add_data(&[3u8; 8], 8);
        let items0 = vec![
            Item { off: o0_lk, len: 8, align: 16, kind: ik::STATIC | ik::IMMUT, who: 10 },
            Item { off: o0_disp, len: 8, align: 16, kind: ik::STATIC | ik::IMMUT, who: 11 },
            Item { off: o0_vt, len: 24, align: 8, kind: ik::CONTENT | ik::IMMUT, who: 0 },
            Item { off: o0_own, len: 8, align: 8, kind: ik::OWNED, who: 0 },
        ];
        let prep0 = prepare(&m0, &base, &items0).unwrap();

        // Shard 1:
        // - static def 10: also `ik::STATIC | ik::IMMUT` -> stays immutable!
        // - static def 11: plain `ik::STATIC` (mutable) -> intersection clears immutability!
        let mut m1 = ModuleBuf::new(&ctx, caps).unwrap();
        let _ = m1.declare_func();
        let o1_lk = m1.add_data(&[0u8; 8], 16);
        m1.add_reloc(o1_lk, RelocTarget::Func(base_fid), 0);
        let o1_disp = m1.add_data(&[1u8; 8], 16);
        let items1 = vec![
            Item { off: o1_lk, len: 8, align: 16, kind: ik::STATIC | ik::IMMUT, who: 10 },
            Item { off: o1_disp, len: 8, align: 16, kind: ik::STATIC, who: 11 },
        ];
        let prep1 = prepare(&m1, &base, &items1).unwrap();

        let apps = vec![
            Appendix { m: m0, funcs: vec![], decl: vec![], items: items0, prep: prep0 },
            Appendix { m: m1, funcs: vec![], decl: vec![], items: items1, prep: prep1 },
        ];
        let shifts = vec![Shift { base_funcs: 0, map: vec![0] }, Shift { base_funcs: 0, map: vec![0] }];
        let ro = vec![vec![], vec![]];
        let (_maps, statics) = super::layout(
            &mut out.data,
            &mut out.relocs,
            &mut out.data_items,
            &mut out.immut_data_items,
            &mut out.pinned_data_items,
            &mut out.vtable_method_relocs,
            &mut out.vtable_method_sigs,
            &base,
            &apps,
            &shifts,
            ro,
        )
        .unwrap();

        assert_eq!(out.data_items.len(), 4);
        assert!(out.immut_data_items.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0), "must be sorted & non-overlapping");
        let lk_off = statics[&10];
        let disp_off = statics[&11];
        assert!(out.immut_data_items.contains(&(lk_off, 8)), "Freeze LocalKey static must be in immut_data_items");
        assert!(out.pinned_data_items.contains(&(lk_off, 8)), "named static must be pinned against content-dedup");
        assert!(out.pinned_data_items.contains(&(disp_off, 8)), "disputed named static must also be pinned");
        assert!(
            !out.immut_data_items.iter().any(|&(o, _)| o == disp_off),
            "disputed static across shards must NOT be in immut_data_items"
        );
        assert!(out.immut_data_items.iter().any(|&(_, len)| len == 24), "immutable vtable content must be included");
        assert!(!out.pinned_data_items.iter().any(|&(_, len)| len == 24), "vtable content must remain dedupable");
        assert_eq!(out.immut_data_items.len(), 2, "only LocalKey static + vtable must be immutable");
        assert_eq!(out.pinned_data_items.len(), 2, "only the 2 named statics must be pinned");
    }
}
