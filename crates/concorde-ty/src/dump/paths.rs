//! Def paths without building them: each def keeps its parent and its last segment, a 64-bit hash of the full path is
//! computed from the parent's, and the text is made on first use (messages, oracle comparisons, the few lookups of
//! well-known items by path). Lookup by path hashes the query and compares the made text of each candidate.

use super::Dump;
use concorde_resolve::consts::{NONE, dk};
use concorde_resolve::output::Def;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

const FNV_INIT: u64 = 0xcbf2_9ce4_8422_2325;

/// High bit of `seg[d].1` marks defs indexed for `find` (non-module defs with a node).
const LISTED_BIT: u32 = 0x8000_0000;
const SEG_HI_MASK: u32 = 0x7FFF_FFFF;

/// Chunk size of `made`: avoids eagerly allocating and zero-faulting ~3.8 MB of `OnceLock<String>` during `build`.
const MADE_CHUNK: usize = 256;

/// Linear `hash` scan threshold before lazily building the open-addressing `(slot_hash, slot_def)` table.
/// Typical builds call `find` ~10-15 times (~25 us/scan vs ~1 ms to allocate & populate 3 MB of hash slots);
/// bulk callers (e.g. oracle) trigger the O(1) index once on call `INDEX_AFTER`.
const INDEX_AFTER: u32 = 16;

/// FNV-1a over `bytes`, continuing from `h` (so the hash of a path is the hash of its parent's path continued with
/// `::` and the segment).
#[inline]
fn fnv(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Appends `pre`, `n` in decimal, `post` (`write!` costs more than the rest of a label).
#[inline]
fn numbered(text: &mut Vec<u8>, pre: &[u8], n: u32, post: &[u8]) {
    text.extend_from_slice(pre);
    let mut digits = [0u8; 10];
    let (mut i, mut n) = (digits.len(), n);
    loop {
        i -= 1;
        digits[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    text.extend_from_slice(&digits[i..]);
    text.extend_from_slice(post);
}

#[inline]
fn append_sym(
    text: &mut Vec<u8>,
    id: u32,
    n_lex: usize,
    sym_lo: &[u32],
    sym_hi: &[u32],
    src: &[u8],
    crate_syms: &[String],
) {
    let i = id as usize;
    if i < n_lex {
        let lo = sym_lo[i];
        if lo == u32::MAX {
            if let Some(s) = concorde_lex::sym::PRESEEDED.get(i) {
                text.extend_from_slice(s.as_bytes());
            }
        } else {
            text.extend_from_slice(&src[lo as usize..sym_hi[i] as usize]);
        }
    } else if let Some(s) = crate_syms.get(i - n_lex) {
        text.extend_from_slice(s.as_bytes());
    } else {
        numbered(text, b"_gensym", id, b"");
    }
}

/// Every def's path in the spelling of `Dump::path`, made lazily.
#[derive(Default)]
pub struct DefPaths {
    /// Per def: the def whose path is the prefix (`NONE` for roots and for paths given whole by an override).
    parent: Vec<u32>,
    /// Per def: `(lo, hi | LISTED_BIT?)` byte range in `text`; bit 31 of `hi` marks defs indexed for `find`.
    seg: Vec<(u32, u32)>,
    text: Vec<u8>,
    /// Per def: FNV-1a of its path.
    hash: Vec<u64>,
    /// Lazy per-def path cache, chunked into blocks of `MADE_CHUNK` so `build` allocates only ~11 KB instead of ~4 MB.
    made: Vec<OnceLock<Box<[OnceLock<String>]>>>,
    /// Open-addressing index `(slot_hash, slot_def)` built lazily after `INDEX_AFTER` calls to `find`.
    index: OnceLock<(Vec<u64>, Vec<u32>)>,
    find_calls: AtomicU32,
}

/// Extra capacity reserved on per-def vectors so `prep::synth`'s opaque/async stand-in defs (`push_child`)
/// never trigger a 2x reallocation of the ~15 MB per-def tables on the serial tail.
const SYNTH_SLACK: usize = 4096;

impl DefPaths {
    /// The paths of every def of `d`. Modules and defs without a node are not indexed for `find` (as the checker's
    /// path table never listed them).
    pub fn build(d: &Dump<'_>) -> DefPaths {
        let n = d.defs.len();
        let cap_n = n + SYNTH_SLACK;
        let sym_lo = d.c.parsed.lex.sym_lo.as_slice();
        let sym_hi = d.c.parsed.lex.sym_hi.as_slice();
        let src = d.c.parsed.src();
        let n_lex = d.c.n_lex_symbols;
        let crate_syms: &[String] = &d.c.crate_sym_names;
        let defs: &[Def] = &d.defs;
        let ordinals: &[u32] = &d.ordinals;
        let strict_join = d.strict_join;
        let overrides = (!d.path_override.is_empty()).then_some(&d.path_override);

        let in_order = defs.iter().enumerate().all(|(k, x)| x.id as usize == k);
        let (parent, seg, text) = if n >= 4096 && overrides.is_none() && in_order {
            const CHUNKS: usize = 4;
            let per = n.div_ceil(CHUNKS).max(1);
            type ChunkPart = (Vec<u32>, Vec<(u32, u32)>, Vec<u8>);
            let parts: Vec<ChunkPart> = std::thread::scope(|sc| {
                let mut hs: Vec<std::thread::ScopedJoinHandle<'_, ChunkPart>> = Vec::with_capacity(CHUNKS - 1);
                let mut last: Option<ChunkPart> = None;
                for c in 0..CHUNKS {
                    let lo = (c * per).min(n);
                    let hi = ((c + 1) * per).min(n);
                    let run = move || -> ChunkPart {
                        let len = hi - lo;
                        let mut p = Vec::with_capacity(len);
                        let mut sg = Vec::with_capacity(len);
                        let mut tx = Vec::with_capacity(len * 12);
                        for (off, def) in defs[lo..hi].iter().enumerate() {
                            let idx = lo + off;
                            let tlo = tx.len() as u32;
                            match def.kind {
                                dk::IMPL | dk::FOREIGN_MOD if strict_join => {
                                    numbered(&mut tx, b"{unjoined#", def.id, b"}")
                                }
                                dk::IMPL => numbered(&mut tx, b"{impl#", ordinals[idx], b"}"),
                                dk::FOREIGN_MOD => numbered(&mut tx, b"{extern#", ordinals[idx], b"}"),
                                dk::FIELD if def.name == NONE => numbered(&mut tx, b"", ordinals[idx], b""),
                                _ => append_sym(&mut tx, def.name, n_lex, sym_lo, sym_hi, src, crate_syms),
                            }
                            p.push(def.parent);
                            let listed = if def.kind != dk::MOD && def.node != NONE { LISTED_BIT } else { 0 };
                            sg.push((tlo, (tx.len() as u32) | listed));
                        }
                        (p, sg, tx)
                    };
                    if c + 1 == CHUNKS {
                        last = Some(run());
                    } else {
                        hs.push(sc.spawn(run));
                    }
                }
                let mut out = Vec::with_capacity(CHUNKS);
                for h in hs {
                    out.push(h.join().unwrap());
                }
                out.push(last.unwrap());
                out
            });
            let total_text: usize = parts.iter().map(|p| p.2.len()).sum();
            let mut parent = Vec::with_capacity(cap_n);
            let mut seg = Vec::with_capacity(cap_n);
            let mut text = Vec::with_capacity(total_text + SYNTH_SLACK * 16);
            for (p, sg, tx) in parts {
                let base = text.len() as u32;
                parent.extend_from_slice(&p);
                if base == 0 {
                    seg.extend_from_slice(&sg);
                } else {
                    seg.extend(sg.into_iter().map(|(a, b)| (a + base, ((b & SEG_HI_MASK) + base) | (b & LISTED_BIT))));
                }
                text.extend_from_slice(&tx);
            }
            (parent, seg, text)
        } else {
            let mut parent = Vec::with_capacity(cap_n);
            let mut seg = Vec::with_capacity(cap_n);
            let mut text: Vec<u8> = Vec::with_capacity(n * 12 + SYNTH_SLACK * 16);
            for def in defs {
                let lo = text.len() as u32;
                if let Some(o) = overrides.and_then(|m| m.get(&def.id)) {
                    text.extend_from_slice(o.as_bytes());
                    parent.push(NONE);
                } else {
                    match def.kind {
                        dk::IMPL | dk::FOREIGN_MOD if strict_join => numbered(&mut text, b"{unjoined#", def.id, b"}"),
                        dk::IMPL => numbered(&mut text, b"{impl#", d.ordinal(def.id) as u32, b"}"),
                        dk::FOREIGN_MOD => numbered(&mut text, b"{extern#", d.ordinal(def.id) as u32, b"}"),
                        dk::FIELD if def.name == NONE => numbered(&mut text, b"", d.ordinal(def.id) as u32, b""),
                        _ => append_sym(&mut text, def.name, n_lex, sym_lo, sym_hi, src, crate_syms),
                    }
                    parent.push(def.parent);
                }
                let listed = if def.kind != dk::MOD && def.node != NONE { LISTED_BIT } else { 0 };
                seg.push((lo, (text.len() as u32) | listed));
            }
            (parent, seg, text)
        };

        // Hashes, parents first (fast path when parent < def, which holds for ~99.9% of defs).
        let mut hash = Vec::with_capacity(cap_n);
        hash.resize(n, 0u64);
        let mut done = vec![0u8; n];
        let mut stack: Vec<u32> = Vec::new();
        for d0 in 0..n {
            if done[d0] != 0 {
                continue;
            }
            let p = parent[d0];
            if p == NONE || p as usize >= n {
                let (lo, hi) = seg[d0];
                hash[d0] = fnv(FNV_INIT, &text[lo as usize..(hi & SEG_HI_MASK) as usize]);
                done[d0] = 1;
                continue;
            }
            if (p as usize) < d0 {
                let (lo, hi) = seg[d0];
                hash[d0] = fnv(fnv(hash[p as usize], b"::"), &text[lo as usize..(hi & SEG_HI_MASK) as usize]);
                done[d0] = 1;
                continue;
            }
            let mut x = d0 as u32;
            while done[x as usize] == 0 {
                stack.push(x);
                let px = parent[x as usize];
                if px == NONE || px as usize >= n {
                    break;
                }
                x = px;
            }
            while let Some(x) = stack.pop() {
                let (lo, hi) = seg[x as usize];
                let px = parent[x as usize];
                let base = if px == NONE || px as usize >= n { FNV_INIT } else { fnv(hash[px as usize], b"::") };
                hash[x as usize] = fnv(base, &text[lo as usize..(hi & SEG_HI_MASK) as usize]);
                done[x as usize] = 1;
            }
        }
        let n_chunks = n.div_ceil(MADE_CHUNK);
        let mut made = Vec::with_capacity(cap_n.div_ceil(MADE_CHUNK));
        made.resize_with(n_chunks, OnceLock::new);
        DefPaths { parent, seg, text, hash, made, index: OnceLock::new(), find_calls: AtomicU32::new(0) }
    }

    pub fn len(&self) -> usize {
        self.parent.len()
    }

    pub fn is_empty(&self) -> bool {
        self.parent.is_empty()
    }

    /// The path of def `d`, made on first use.
    pub fn get(&self, d: usize) -> Option<&String> {
        if d >= self.parent.len() {
            return None;
        }
        let chunk = self.made[d / MADE_CHUNK]
            .get_or_init(|| std::iter::repeat_with(OnceLock::new).take(MADE_CHUNK).collect());
        Some(chunk[d % MADE_CHUNK].get_or_init(|| {
            let (lo, hi) = self.seg[d];
            let seg = String::from_utf8_lossy(&self.text[lo as usize..(hi & SEG_HI_MASK) as usize]);
            match self.parent[d] {
                p if p == NONE || p as usize >= self.len() => seg.into_owned(),
                p => format!("{}::{}", self.get(p as usize).map_or("", |s| s.as_str()), seg),
            }
        }))
    }

    /// Whether def `d`'s path is `path` (hashes first; the text is made only when they agree).
    pub fn is(&self, d: usize, path: &str) -> bool {
        self.hash.get(d) == Some(&fnv(FNV_INIT, path.as_bytes())) && self.get(d).is_some_and(|p| p == path)
    }

    /// Adds a def whose path is `parent`'s continued with `seg` (defs made after collection). Not indexed for `find`.
    pub fn push_child(&mut self, parent: u32, seg: &str) {
        let lo = self.text.len() as u32;
        self.text.extend_from_slice(seg.as_bytes());
        let base = self.hash.get(parent as usize).map_or(FNV_INIT, |&h| fnv(h, b"::"));
        self.hash.push(fnv(base, seg.as_bytes()));
        self.parent.push(parent);
        self.seg.push((lo, self.text.len() as u32));
        if self.parent.len() > self.made.len() * MADE_CHUNK {
            self.made.push(OnceLock::new());
        }
    }

    fn get_or_build_index(&self) -> &(Vec<u64>, Vec<u32>) {
        self.index.get_or_init(|| {
            let n = self.seg.len();
            let n_listed = self.seg.iter().filter(|&&(_, hi)| hi & LISTED_BIT != 0).count();
            let cap = (n_listed * 2).next_power_of_two().max(16);
            let (mut slot_hash, mut slot_def) = (vec![0u64; cap], vec![NONE; cap]);
            let mask = cap - 1;
            for d in 0..n {
                if self.seg[d].1 & LISTED_BIT == 0 {
                    continue;
                }
                let h = self.hash[d];
                let mut s = h as usize & mask;
                while slot_def[s] != NONE {
                    s = (s + 1) & mask;
                }
                slot_hash[s] = h;
                slot_def[s] = d as u32;
            }
            (slot_hash, slot_def)
        })
    }

    /// The indexed defs whose path is `path`, in def order.
    pub fn find<'s>(&'s self, path: &'s str) -> impl Iterator<Item = u32> + 's {
        let h = fnv(FNV_INIT, path.as_bytes());
        let idx = if let Some(ix) = self.index.get() {
            Some(ix)
        } else if self.find_calls.fetch_add(1, Ordering::Relaxed) >= INDEX_AFTER {
            Some(self.get_or_build_index())
        } else {
            None
        };
        let (cap, mut s) = match idx {
            Some((_, slot_def)) => {
                let cap = slot_def.len();
                (cap, if cap == 0 { 0 } else { h as usize & (cap - 1) })
            }
            None => (0, 0),
        };
        let mut scan_pos = 0usize;
        std::iter::from_fn(move || {
            if let Some((slot_hash, slot_def)) = idx {
                while cap != 0 && slot_def[s] != NONE {
                    let (sh, sd) = (slot_hash[s], slot_def[s]);
                    s = (s + 1) & (cap - 1);
                    if sh == h && self.get(sd as usize).is_some_and(|p| p == path) {
                        return Some(sd);
                    }
                }
                None
            } else {
                let n = self.hash.len();
                while scan_pos < n {
                    let d = scan_pos;
                    scan_pos += 1;
                    if self.hash[d] == h
                        && self.seg[d].1 & LISTED_BIT != 0
                        && self.get(d).is_some_and(|p| p == path)
                    {
                        return Some(d as u32);
                    }
                }
                None
            }
        })
    }
}

impl std::ops::Index<usize> for DefPaths {
    type Output = String;
    fn index(&self, d: usize) -> &String {
        self.get(d).expect("def path index out of range")
    }
}
