//! Def paths without building them: each def keeps its parent and its last segment, a 64-bit hash of the full path is
//! computed from the parent's, and the text is made on first use (messages, oracle comparisons, the few lookups of
//! well-known items by path). Lookup by path hashes the query and compares the made text of each candidate.

use super::Dump;
use concorde_resolve::consts::{NONE, dk};
use std::sync::OnceLock;

const FNV_INIT: u64 = 0xcbf2_9ce4_8422_2325;

/// FNV-1a over `bytes`, continuing from `h` (so the hash of a path is the hash of its parent's path continued with
/// `::` and the segment).
fn fnv(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Appends `pre`, `n` in decimal, `post` (`write!` costs more than the rest of a label).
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

/// Every def's path in the spelling of `Dump::path`, made lazily.
#[derive(Default)]
pub struct DefPaths {
    /// Per def: the def whose path is the prefix (`NONE` for roots and for paths given whole by an override).
    parent: Vec<u32>,
    /// Per def: the last segment (or the whole path), a byte range of `text`.
    seg: Vec<(u32, u32)>,
    text: Vec<u8>,
    /// Per def: FNV-1a of its path.
    hash: Vec<u64>,
    made: Vec<OnceLock<String>>,
    /// Open-addressing index `(path hash, def)` of the defs `Dump` lists by path, inserted in def order; `NONE` is
    /// an empty slot. Defs with equal hashes sit on one probe run in def order.
    slot_hash: Vec<u64>,
    slot_def: Vec<u32>,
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
        let mut parent = Vec::with_capacity(cap_n);
        let mut seg = Vec::with_capacity(cap_n);
        let mut text: Vec<u8> = Vec::with_capacity(n * 12 + SYNTH_SLACK * 16);
        let sym = d.c.sym_bytes_fn();
        let overrides = (!d.path_override.is_empty()).then_some(&d.path_override);
        for def in &d.defs {
            let lo = text.len() as u32;
            if let Some(o) = overrides.and_then(|m| m.get(&def.id)) {
                text.extend_from_slice(o.as_bytes());
                parent.push(NONE);
            } else {
                match def.kind {
                    dk::IMPL | dk::FOREIGN_MOD if d.strict_join => numbered(&mut text, b"{unjoined#", def.id, b"}"),
                    dk::IMPL => numbered(&mut text, b"{impl#", d.ordinal(def.id) as u32, b"}"),
                    dk::FOREIGN_MOD => numbered(&mut text, b"{extern#", d.ordinal(def.id) as u32, b"}"),
                    dk::FIELD if def.name == NONE => numbered(&mut text, b"", d.ordinal(def.id) as u32, b""),
                    _ => text.extend_from_slice(&sym(def.name)),
                }
                parent.push(def.parent);
            }
            seg.push((lo, text.len() as u32));
        }
        // Hashes, parents first (a def's parent may come after it).
        let mut hash = Vec::with_capacity(cap_n);
        hash.resize(n, 0u64);
        let mut done = vec![false; n];
        let mut stack: Vec<u32> = vec![];
        for d0 in 0..n as u32 {
            let mut x = d0;
            while !done[x as usize] {
                stack.push(x);
                let p = parent[x as usize];
                if p == NONE || p as usize >= n {
                    break;
                }
                x = p;
            }
            while let Some(x) = stack.pop() {
                let (lo, hi) = seg[x as usize];
                let p = parent[x as usize];
                let base = if p == NONE || p as usize >= n { FNV_INIT } else { fnv(hash[p as usize], b"::") };
                hash[x as usize] = fnv(base, &text[lo as usize..hi as usize]);
                done[x as usize] = true;
            }
        }
        let listed = |x: &concorde_resolve::output::Def| x.kind != dk::MOD && x.node != NONE;
        let n_listed = d.defs.iter().filter(|x| listed(x)).count();
        let cap = (n_listed * 2).next_power_of_two().max(16);
        let (mut slot_hash, mut slot_def) = (vec![0u64; cap], vec![NONE; cap]);
        for def in d.defs.iter().filter(|x| listed(x)) {
            let h = hash[def.id as usize];
            let mut s = h as usize & (cap - 1);
            while slot_def[s] != NONE {
                s = (s + 1) & (cap - 1);
            }
            slot_hash[s] = h;
            slot_def[s] = def.id;
        }
        let mut made = Vec::with_capacity(cap_n);
        made.resize_with(n, OnceLock::new);
        DefPaths { parent, seg, text, hash, made, slot_hash, slot_def }
    }

    pub fn len(&self) -> usize {
        self.parent.len()
    }

    pub fn is_empty(&self) -> bool {
        self.parent.is_empty()
    }

    /// The path of def `d`, made on first use.
    pub fn get(&self, d: usize) -> Option<&String> {
        let cell = self.made.get(d)?;
        Some(cell.get_or_init(|| {
            let (lo, hi) = self.seg[d];
            let seg = String::from_utf8_lossy(&self.text[lo as usize..hi as usize]);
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
        self.made.push(OnceLock::new());
    }

    /// The indexed defs whose path is `path`, in def order.
    pub fn find<'s>(&'s self, path: &'s str) -> impl Iterator<Item = u32> + 's {
        let cap = self.slot_def.len();
        let h = fnv(FNV_INIT, path.as_bytes());
        let mut s = if cap == 0 { 0 } else { h as usize & (cap - 1) };
        std::iter::from_fn(move || {
            while cap != 0 && self.slot_def[s] != NONE {
                let (sh, sd) = (self.slot_hash[s], self.slot_def[s]);
                s = (s + 1) & (cap - 1);
                if sh == h && self.get(sd as usize).is_some_and(|p| p == path) {
                    return Some(sd);
                }
            }
            None
        })
    }
}

impl std::ops::Index<usize> for DefPaths {
    type Output = String;
    fn index(&self, d: usize) -> &String {
        self.get(d).expect("def path index out of range")
    }
}
