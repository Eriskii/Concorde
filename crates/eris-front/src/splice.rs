//! Seam 2: the expander's arena (original files plus appended expansion segments) to the arena the later stages read.
//!
//! The resolver finds an item's container by arena contiguity (a stack of open subtrees), not by `parent` links, so an
//! expansion appended at the end of the arena would have no parent. This pass writes a new arena in which
//!   * each crate is one contiguous range (files of a crate in load order; `FILE` roots stay separate roots, linked to
//!     their `mod name;` by `ModFile`, as in the layout the resolver was proven on),
//!   * the items an expansion made are children of the node the call was a child of, after the written ones, in the
//!     order rustc's expansion queue makes them (see `ranks`; this is what numbers `{impl#N}` the way rustc does),
//!     and the expanded `MACRO_CALL` node is dropped,
//!   * everything cfg removed is gone (`dead` subtrees are not copied).
//!
//! It is what a parse of the fully expanded text would give. Token indices are untouched.

use crate::adapt::CrateMap;
use eris_expand::arena::{NONE, k};
use eris_expand::driver::Expander;
use eris_load::Loaded;
use eris_load::output::FileKind;
use eris_resolve::ModFile;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

#[derive(Default)]
pub struct Merged {
    pub head: Vec<u32>,
    pub parent: Vec<u32>,
    pub size: Vec<u32>,
    pub tok_lo: Vec<u32>,
    pub tok_hi: Vec<u32>,
    pub payload: Vec<u32>,
    /// Old node (expander arena) to new node, `NONE` if dropped.
    pub new_of: Vec<u32>,
    /// Per compact crate id: `[lo, hi)` of its nodes and its root `FILE`.
    pub range: Vec<(u32, u32)>,
    pub root: Vec<u32>,
    /// Every emitted file root, in order, with its load file index.
    pub files: Vec<(u32, u32)>,
    pub mod_files: Vec<ModFile>,
    pub n_dead_dropped: usize,
}

struct Cx<'a> {
    ex: &'a Expander,
    m: Merged,
    /// Expansion index of each old node that was expanded (a flat table: a hash lookup per node costs 20 ms).
    exp_at: Vec<u32>,
    /// Position of each expansion in rustc's queue.
    rank: Vec<u32>,
}

/// The order rustc creates the defs of expansion outputs in: its queue is FIFO, an expansion's output is integrated
/// (and its defs numbered) when it is expanded, and the calls found in an output go to the back. So: all calls of
/// the source in document order, then the calls those outputs made (in the order of the outputs), and so on.
fn ranks(ex: &Expander) -> Vec<u32> {
    let n = ex.expansions.len();
    let mut root_exp = std::collections::HashMap::new();
    for (i, e) in ex.expansions.iter().enumerate() {
        if e.root != NONE {
            root_exp.insert(e.root, i as u32);
        }
    }
    // Parent expansion (the one whose output holds the call) and depth.
    let parent: Vec<u32> = ex
        .expansions
        .iter()
        .map(|e| {
            let mut x = e.node;
            while x != NONE {
                let p = ex.arena.parent[x as usize];
                if p != NONE
                    && let Some(&pe) = root_exp.get(&x)
                {
                    return pe;
                }
                x = p;
            }
            NONE
        })
        .collect();
    let mut depth = vec![0u32; n];
    let mut order: Vec<u32> = (0..n as u32).collect();
    // Parents were made before their children (a child is found in the output), so one pass in index order works.
    for i in 0..n {
        depth[i] = if parent[i] == NONE { 0 } else { depth[parent[i] as usize] + 1 };
    }
    let mut rank = vec![0u32; n];
    order.sort_by_key(|&i| depth[i as usize]);
    let (mut start, mut next) = (0, 0u32);
    while start < n {
        let d = depth[order[start] as usize];
        let end = start + order[start..].iter().take_while(|&&i| depth[i as usize] == d).count();
        let level = &mut order[start..end];
        level.sort_by_key(|&i| {
            (
                if parent[i as usize] == NONE { 0 } else { rank[parent[i as usize] as usize] },
                ex.expansions[i as usize].node,
            )
        });
        for &i in level.iter() {
            rank[i as usize] = next;
            next += 1;
        }
        start = end;
    }
    rank
}

/// `(rank, expansion)`: rustc's expansion queue order (see `ranks`).
type Queue = BinaryHeap<Reverse<(u32, u32)>>;

impl Cx<'_> {
    /// Emits the children of `old_parent` under `new_parent`: the written ones in place, then what expansions made, in
    /// the order the expansions were made (rustc numbers `{impl#N}` and the other disambiguated defs in that order:
    /// hand-written items first, then each expansion's items in the order of its queue).
    fn children(&mut self, written: impl Iterator<Item = usize>, new_parent: u32) {
        let mut queue = Queue::new();
        for c in written {
            self.item(c as u32, new_parent, &mut queue);
        }
        while let Some(Reverse((_, e))) = queue.pop() {
            let root = self.ex.expansions[e as usize].root;
            if root != NONE {
                for c in self.ex.arena.children(root as usize) {
                    self.item(c as u32, new_parent, &mut queue);
                }
            }
        }
    }

    /// Emits the live subtree of `old` under `parent`; an expanded call is queued instead (its output follows).
    fn item(&mut self, old: u32, parent: u32, queue: &mut Queue) {
        let ex = self.ex;
        if ex.dead[old as usize] != 0 {
            self.m.n_dead_dropped += 1;
            return;
        }
        let kd = ex.arena.kind(old as usize);
        let exp = self.exp_at[old as usize];
        if kd == k::MACRO_CALL && exp != NONE {
            queue.push(Reverse((self.rank[exp as usize], exp)));
            return;
        }
        let new = self.m.head.len() as u32;
        let a = &ex.arena;
        let i = old as usize;
        self.m.head.push(a.head[i]);
        self.m.parent.push(parent);
        self.m.size.push(0);
        self.m.tok_lo.push(a.tok_lo[i]);
        self.m.tok_hi.push(a.tok_hi[i]);
        self.m.payload.push(a.payload[i]);
        self.m.new_of[i] = new;
        self.children(a.children(i), new);
        self.m.size[new as usize] = self.m.head.len() as u32 - new;
        // Derives: the impls follow the item, as siblings.
        if exp != NONE && ex.expansions[exp as usize].macro_id == NONE {
            queue.push(Reverse((self.rank[exp as usize], exp)));
        }
    }
}

/// Builds the merged arena of everything `ex` expanded. `ld` gives the files (their order and crates).
pub fn splice(ex: &Expander, ld: &Loaded, map: &CrateMap) -> Merged {
    let n_old = ex.arena.len();
    let cap = ld.n_nodes + ld.n_nodes / 16;
    let mut exp_at = vec![NONE; n_old];
    for (&node, &e) in &ex.exp_of {
        exp_at[node as usize] = e;
    }
    let mut cx = Cx {
        ex,
        exp_at,
        rank: ranks(ex),
        m: Merged {
            head: Vec::with_capacity(cap),
            parent: Vec::with_capacity(cap),
            size: Vec::with_capacity(cap),
            tok_lo: Vec::with_capacity(cap),
            tok_hi: Vec::with_capacity(cap),
            payload: Vec::with_capacity(cap),
            new_of: vec![NONE; n_old],
            ..Default::default()
        },
    };
    // Files by crate, in load order.
    let mut by_crate: Vec<Vec<u32>> = vec![vec![]; map.to_load.len()];
    for (fi, f) in ld.files.iter().enumerate() {
        let c = map.to_ex[f.crate_id as usize];
        let root = ld.file_node[fi];
        if c == NONE || root == NONE || !matches!(f.kind, FileKind::Root | FileKind::Module) {
            continue;
        }
        // A module file the expander never linked (its `mod` is dead or was never reached) is not part of the crate.
        if f.kind == FileKind::Module && ex.arena.parent[root as usize] == NONE {
            continue;
        }
        by_crate[c as usize].push(fi as u32);
    }
    for (c, files) in by_crate.iter().enumerate() {
        let lo = cx.m.head.len() as u32;
        for &fi in files {
            let root = ld.file_node[fi as usize];
            if ex.dead[root as usize] != 0 {
                continue;
            }
            let new = cx.m.head.len() as u32;
            let i = root as usize;
            let a = &ex.arena;
            cx.m.head.push(a.head[i]);
            cx.m.parent.push(NONE);
            cx.m.size.push(0);
            cx.m.tok_lo.push(a.tok_lo[i]);
            cx.m.tok_hi.push(a.tok_hi[i]);
            cx.m.payload.push(a.payload[i]);
            cx.m.new_of[i] = new;
            cx.children(a.children(i), new);
            cx.m.size[new as usize] = cx.m.head.len() as u32 - new;
            cx.m.files.push((new, fi));
            if f_is_root(ld, fi) {
                cx.m.root.push(new);
            } else {
                let decl = cx.m.new_of[a.parent[i] as usize];
                if decl != NONE {
                    cx.m.mod_files.push(ModFile { decl_node: decl, file_node: new });
                }
            }
        }
        cx.m.range.push((lo, cx.m.head.len() as u32));
        debug_assert_eq!(cx.m.root.len(), c + 1);
    }
    cx.m
}

fn f_is_root(ld: &Loaded, fi: u32) -> bool {
    ld.files[fi as usize].kind == FileKind::Root
}
