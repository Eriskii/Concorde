//! The arena and table walks of the header kernels (`select.metal`, `defs.metal`, `conts.metal`, `vis.metal`,
//! `entries.metal`, `imports_prep.metal`, and the helpers of `common.metal` and `tables.metal`), counting the steps each
//! takes (`steps::header_steps`).

use super::bodies::{Arena, is_def_kind, kk};
use crate::consts::{NONE, PUBLIC, fuel};
use concorde_lex::sym;
use concorde_syntax::ast as k;

/// Iterations of a lower bound search for `key` in the sorted `a` (at most 40, as the kernels' `BIN_STEPS`).
pub(super) fn lb<T: Ord + Copy>(a: &[T], key: T) -> (usize, u64) {
    let (mut lo, mut hi, mut f) = (0, a.len(), 0);
    while f < 40 && lo < hi {
        f += 1;
        let mid = (lo + hi) / 2;
        if a[mid] < key { lo = mid + 1 } else { hi = mid }
    }
    (lo, f)
}

/// The columns the header kernels read.
pub(super) struct H<'a> {
    pub a: &'a Arena<'a>,
    pub dead: Option<&'a [u32]>,
    pub crates: &'a [[u32; 4]],
    pub dnode: &'a [u32],
    pub d0: &'a [[u32; 4]],
    pub d1: &'a [[u32; 4]],
    pub cinfo: &'a [[u32; 4]],
    pub croot: &'a [u32],
    pub mf_file: &'a [u32],
    pub mf_decl: &'a [u32],
    pub ext_key: &'a [u64],
}

impl H<'_> {
    pub fn kind(&self, i: u32) -> u32 {
        self.a.kind(i)
    }

    /// `def_ancestor`: the node and the steps.
    pub fn def_ancestor(&self, i: u32) -> (u32, u64) {
        let (mut p, mut s) = (self.a.parent[i as usize], 0);
        while p != NONE && s < fuel::UP as u64 {
            s += 1;
            let x = self.kind(p);
            if x == kk(k::FILE) || is_def_kind(x) {
                return (p, s);
            }
            p = self.a.parent[p as usize];
        }
        (NONE, s)
    }

    /// `attr_bits`: the leading attributes of `i`.
    pub fn attrs(&self, i: u32) -> u64 {
        let (end, mut c, mut s) = (i + self.a.size(i), i + 1, 0);
        while c < end && self.kind(c) == kk(k::ATTR) {
            s += 1;
            c += self.a.size(c);
        }
        s
    }

    /// `find_child`: the child and the steps.
    pub fn find_child(&self, i: u32, x: u32) -> (u32, u64) {
        let (end, mut c, mut seen, mut s) = (i + self.a.size(i), i + 1, 0, 0);
        while c < end && seen < 16 {
            s += 1;
            let ck = self.kind(c);
            if ck == x {
                return (c, s);
            }
            if ck != kk(k::ATTR) {
                seen += 1;
            }
            c += self.a.size(c);
        }
        (NONE, s)
    }

    pub fn crate_of_node(&self, node: u32) -> u64 {
        let k = self.crates.iter().position(|c| node >= c[1] && node < c[2]);
        k.map_or(self.crates.len(), |k| k + 1) as u64
    }

    pub fn def_of_node(&self, node: u32) -> (u32, u64) {
        let (j, s) = lb(self.dnode, node);
        (if j < self.dnode.len() && self.dnode[j] == node { j as u32 } else { NONE }, s)
    }

    pub fn ext_lookup(&self, krate: u32, name: u32) -> u64 {
        lb(self.ext_key, (krate as u64) << 32 | name as u64).1
    }

    /// `is_ancestor_or_self` (the steps).
    pub fn ancestor_steps(&self, anc: u32, mut c: u32) -> u64 {
        let mut s = 0;
        while c != NONE && s < fuel::CONTS as u64 {
            s += 1;
            if c == anc {
                break;
            }
            c = self.cinfo[c as usize][1];
        }
        s
    }

    /// `node_vis`: the visibility and the steps.
    pub fn node_vis(&self, node: u32, module: u32) -> (u32, u64) {
        if module == NONE {
            return (PUBLIC, 0);
        }
        let v = self.a.flags(node) & k::VIS_MASK;
        if v == k::VIS_PUB {
            return (PUBLIC, 0);
        }
        if v == k::VIS_CRATE {
            return (self.croot[self.cinfo[module as usize][3] as usize], 0);
        }
        if v != k::VIS_IN {
            return (module, 0);
        }
        let (vp, mut s) = self.find_child(node, kk(k::VIS_PATH));
        if vp == NONE {
            return (module, s);
        }
        let end = vp + self.a.size(vp);
        let mut nseg = 0;
        let mut c = vp + 1;
        while c < end {
            nseg += 1;
            c += self.a.size(c);
        }
        s += nseg;
        let mut c = vp + 1;
        while c < end && self.a.payload[c as usize] == sym::KW_SUPER {
            s += 1;
            c += self.a.size(c);
        }
        // The module chain up to the path's start, then `ancestor_module`: at most twice the chain.
        let mut c3 = module;
        while c3 != NONE {
            s += 2;
            c3 = self.cinfo[c3 as usize][1];
        }
        (module, s)
    }

    /// `scope_def_of`: the module's def and the steps.
    pub fn scope_def_of(&self, pn: u32) -> (u32, u64) {
        if pn == NONE {
            return (NONE, 0);
        }
        if self.kind(pn) == kk(k::FILE) {
            if let Some(c) = self.crates.iter().position(|c| c[0] == pn) {
                let (d, s) = self.def_of_node(pn);
                return (d, c as u64 + 1 + s);
            }
            let (j, s) = lb(self.mf_file, pn);
            if j < self.mf_file.len() && self.mf_file[j] == pn {
                let (d, s2) = self.def_of_node(self.mf_decl[j]);
                return (d, self.crates.len() as u64 + s + s2);
            }
            return (NONE, self.crates.len() as u64 + s);
        }
        self.def_of_node(pn)
    }

    pub fn is_item_node(&self, i: u32) -> bool {
        let x = self.kind(i);
        if x == kk(k::USE_TREE) {
            return self.a.flags(i) & k::F_GROUP == 0;
        }
        x == kk(k::FILE) || is_def_kind(x)
    }

    /// The use trees from `leaf` up (at most 16) and the `USE` item.
    pub fn tree_chain(&self, leaf: u32) -> (Vec<u32>, u32) {
        let (mut chain, mut t) = (vec![], leaf);
        while chain.len() < 16 {
            chain.push(t);
            let p = self.a.parent[t as usize];
            if p == NONE {
                break;
            }
            if self.kind(p) == kk(k::USE_TREE) {
                t = p;
                continue;
            }
            return (chain, if self.kind(p) == kk(k::USE) { p } else { NONE });
        }
        (chain, NONE)
    }

    pub fn tree_segs(&self, t: u32) -> u64 {
        let (end, mut c, mut n) = (t + self.a.size(t), t + 1, 0);
        while c < end && self.kind(c) == kk(k::PATH_SEG) {
            n += 1;
            c += self.a.size(c);
        }
        n
    }
}
