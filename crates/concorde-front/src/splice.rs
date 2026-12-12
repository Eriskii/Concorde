//! Seam 2: the expander's arena (original files plus appended expansion segments) to the arena the later stages read.
//!
//! The resolver finds an item's container by arena contiguity (a stack of open subtrees), not by `parent` links, so an
//! expansion appended at the end of the arena would have no parent. This pass writes a new arena in which
//!   * each crate is one contiguous range (files of a crate in load order; `FILE` roots stay separate roots, linked to
//!     their `mod name;` by `ModFile`, as in the layout the resolver was proven on),
//!   * the items an expansion made are children of the node the call was a child of, after the written ones, in the
//!     order rustc's expansion makes them (see `ranks`; this is what numbers `{impl#N}` and `{extern#N}` the way rustc
//!     does),
//!     and the expanded `MACRO_CALL` node is dropped,
//!   * everything cfg removed is gone (`dead` subtrees are not copied).
//!
//! It is what a parse of the fully expanded text would give. Token indices are untouched. Bodies parsed by the
//! expander (`Expander::body_root`) are emitted under their leaves (`body.rs`).

mod body;
mod types;

use crate::adapt::CrateMap;
use crate::cfgattr::{self, CfgAttrStats};
use crate::upload::{self, Dst};
use concorde_expand::arena::{NONE, k};
use concorde_expand::driver::Expander;
use concorde_gpu::{GpuBuffer, MetalContext};
use concorde_load::Loaded;
use concorde_load::output::FileKind;
use concorde_resolve::ModFile;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

/// Per-node flags the splice records besides the arena (`Cols::flags`).
pub mod flag {
    /// A body node whose subtree holds no item: the type stage skips it (it lowers item headers only).
    pub const NOT_HEADER: u32 = 1;
}

/// The six arena columns and the node flags, allocated at an upper bound (the expander's arena) and filled by
/// `splice`.
pub struct Cols {
    pub head: GpuBuffer<u32>,
    pub parent: GpuBuffer<u32>,
    pub size: GpuBuffer<u32>,
    pub tok_lo: GpuBuffer<u32>,
    pub tok_hi: GpuBuffer<u32>,
    pub payload: GpuBuffer<u32>,
    /// `flag::*` per node.
    pub flags: GpuBuffer<u32>,
}

impl Cols {
    pub fn alloc(ctx: &MetalContext, cap: usize) -> Result<Cols, String> {
        let a = || ctx.alloc_buffer::<u32>(cap);
        Ok(Cols { head: a()?, parent: a()?, size: a()?, tok_lo: a()?, tok_hi: a()?, payload: a()?, flags: a()? })
    }

    pub fn cap(&self) -> usize {
        self.head.len()
    }

    pub fn columns(&self) -> Vec<&GpuBuffer<u32>> {
        vec![&self.head, &self.parent, &self.size, &self.tok_lo, &self.tok_hi, &self.payload, &self.flags]
    }

    /// Touches the first `n` elements of every column, so the page faults happen on the calling thread now.
    pub fn prefault(&mut self, n: usize) {
        for c in [
            &mut self.head,
            &mut self.parent,
            &mut self.size,
            &mut self.tok_lo,
            &mut self.tok_hi,
            &mut self.payload,
            &mut self.flags,
        ] {
            let s = c.as_mut_slice();
            let n = n.min(s.len());
            // One write per 16 KiB page (4096 words).
            for i in (0..n).step_by(4096) {
                unsafe { std::ptr::write_volatile(&mut s[i], 0) };
            }
        }
    }
}

struct SendCols(Cols);
// SAFETY: Metal buffers are thread-safe objects; the memory is only touched by one thread at a time here.
unsafe impl Send for SendCols {}

/// `Cols::prefault` running on a thread of its own.
pub struct Prefault(std::thread::JoinHandle<SendCols>);

impl Cols {
    /// Prefaults the first `n` elements of every column on a helper thread (during the expansion).
    pub fn prefault_async(self, n: usize) -> Prefault {
        let c = SendCols(self);
        Prefault(std::thread::spawn(move || {
            let mut c = c;
            c.0.prefault(n);
            c
        }))
    }
}

impl Prefault {
    pub fn join(self) -> Cols {
        self.0.join().expect("prefault thread panicked").0
    }
}

/// What is known about the merged arena besides its columns (`Cols`, which the later stages take over).
pub struct Merged {
    /// Nodes.
    pub n: usize,
    /// Old node (expander arena) of each new node; `new_of` is its inverse.
    pub old: Vec<u32>,
    /// Per compact crate id: `[lo, hi)` of its nodes and its root `FILE`.
    pub range: Vec<(u32, u32)>,
    pub root: Vec<u32>,
    /// Every emitted file root, in order, with its load file index.
    pub files: Vec<(u32, u32)>,
    pub mod_files: Vec<ModFile>,
    pub n_dead_dropped: usize,
    /// `cfg_attr` applied to the emitted rows (`cfgattr::row`).
    pub cfg_attr: CfgAttrStats,
    /// Some body was emitted (`Cols::flags` marks its nodes).
    pub bodies: bool,
    /// The leaves (`FN_BODY`, `CONST_INIT`) a body was emitted under, ascending.
    pub body_leaves: Vec<u32>,
    /// Type paths and trait bounds under those leaves and outside every item-free body subtree: a bound on the
    /// records of the body resolver's header pass (`Resolved::body_heads_begin`).
    pub head_cap: usize,
    /// New node of the definition of every `macro` (2.0, opaque) macro that was emitted (`inputs::ctx_tables`).
    pub opaque_defs: HashMap<u32, u32>,
}

impl Merged {
    /// Old node to new node, `NONE` if dropped (`n_old` nodes in the expander's arena).
    pub fn new_of(&self, n_old: usize) -> Vec<u32> {
        let mut v = vec![NONE; n_old];
        for (new, &old) in self.old.iter().enumerate() {
            v[old as usize] = new as u32;
        }
        v
    }
}

/// `[head, parent, size, tok_lo, tok_hi, payload, old node, flag::*]` of a node; `parent` and the node numbers are
/// local to the file's subtree until it is placed.
type Row = [u32; 8];

thread_local! {
    /// Worker-local rows of the subtree being emitted (reused from file to file).
    static SCRATCH: std::cell::RefCell<Vec<Row>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// One file's subtree, emitted on its own (files are independent: an expansion output lands under the node its call
/// was a child of, in the same file).
struct Cx<'a> {
    ex: &'a Expander,
    /// Expansion index of each old node that was expanded (a flat table: a hash lookup per node costs 20 ms).
    exp_at: &'a [u32],
    /// Position of each expansion in rustc's queue.
    rank: &'a [u32],
    /// Bit per old node: a `mod name;` declaration some loaded file stands for (its new number is wanted).
    want: &'a [u64],
    rows: Vec<Row>,
    /// `(old, local)` of the wanted nodes emitted.
    decls: Vec<(u32, u32)>,
    dead: usize,
    /// Item nodes emitted so far (`body.rs` tells item-free body subtrees by it).
    items: usize,
    /// Bodies emitted, and their leaves (local row numbers).
    bodies: usize,
    leaves: Vec<u32>,
}

/// The order rustc creates the defs of expansion outputs in. `fully_expand_fragment` keeps its invocations on a stack
/// (the collected ones pushed in reverse, the next one popped from the end), and an expansion's output is integrated
/// (its defs numbered) when it is expanded: a depth-first walk in document order. So: the first call of the source,
/// then the calls its output made (each with its own, recursively), then the next call of the source, and so on;
/// derives follow the item they are on like any call there. (libc's `cfg_if!` recurses once per arm, so an extern
/// block of a late arm is numbered before the blocks of the next `cfg_if!`, and a macro's derived impls before the
/// next call's impls.)
fn ranks(ex: &Expander) -> Vec<u32> {
    let n = ex.expansions.len();
    let roots = ex.expansions.iter().enumerate().filter(|(_, e)| e.root != NONE).map(|(i, e)| (e.root, i as u32));
    let root_exp = RootMap::new(roots);
    // Parent expansion (the one whose output holds the call); NONE for a call in a source file.
    let parent: Vec<u32> = ex
        .expansions
        .iter()
        .map(|e| {
            let mut x = e.node;
            while x != NONE {
                let p = ex.arena.parent[x as usize];
                if p != NONE
                    && let Some(pe) = root_exp.get(x)
                {
                    return pe;
                }
                x = p;
            }
            NONE
        })
        .collect();
    // Children of each expansion (slot n: the calls in source files), in document order, as one CSR table.
    let slot = |i: usize| if parent[i] == NONE { n } else { parent[i] as usize };
    let mut start = vec![0u32; n + 3];
    for i in 0..n {
        start[slot(i) + 2] += 1;
    }
    for i in 2..n + 3 {
        start[i] += start[i - 1];
    }
    let mut kids = vec![0u32; n];
    for i in 0..n {
        let c = &mut start[slot(i) + 1];
        kids[*c as usize] = i as u32;
        *c += 1;
    }
    for p in 0..=n {
        kids[start[p] as usize..start[p + 1] as usize].sort_by_key(|&i| ex.expansions[i as usize].node);
    }
    // Pre-order walk with an explicit stack of (parent slot, next child position).
    let mut rank = vec![NONE; n];
    let mut next = 0u32;
    let mut stack = vec![(n, start[n])];
    while let Some(top) = stack.last_mut() {
        let (p, at) = *top;
        if at == start[p + 1] {
            stack.pop();
            continue;
        }
        top.1 += 1;
        let c = kids[at as usize] as usize;
        rank[c] = next;
        next += 1;
        stack.push((c, start[c]));
    }
    // Every expansion is reached: parents were made before their children, so the parent links form a forest.
    debug_assert!(rank.iter().all(|&r| r != NONE));
    rank
}

/// Expansion root node -> expansion: open addressing with a multiplicative hash (the walks of `ranks` look up about
/// 150,000 nodes of the std graph; a `HashMap` costs 0.6 ms more there).
struct RootMap {
    keys: Vec<u32>,
    vals: Vec<u32>,
    mask: usize,
}

impl RootMap {
    fn new(items: impl Iterator<Item = (u32, u32)>) -> RootMap {
        let items: Vec<(u32, u32)> = items.collect();
        let cap = (items.len() * 2).next_power_of_two().max(16);
        let mut m = RootMap { keys: vec![NONE; cap], vals: vec![NONE; cap], mask: cap - 1 };
        for (k, v) in items {
            let mut s = m.slot(k);
            while m.keys[s] != NONE && m.keys[s] != k {
                s = (s + 1) & m.mask;
            }
            // A later expansion with the same root wins, as with `HashMap::insert`.
            (m.keys[s], m.vals[s]) = (k, v);
        }
        m
    }

    fn slot(&self, k: u32) -> usize {
        (k.wrapping_mul(0x9E37_79B1) >> 7) as usize & self.mask
    }

    fn get(&self, k: u32) -> Option<u32> {
        let mut s = self.slot(k);
        while self.keys[s] != NONE {
            if self.keys[s] == k {
                return Some(self.vals[s]);
            }
            s = (s + 1) & self.mask;
        }
        None
    }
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
            self.dead += 1;
            return;
        }
        let kd = ex.arena.kind(old as usize);
        let exp = self.exp_at[old as usize];
        if kd == k::MACRO_CALL && exp != NONE {
            queue.push(Reverse((self.rank[exp as usize], exp)));
            return;
        }
        let a = &ex.arena;
        let i = old as usize;
        // An expanded type macro of a header: its output in place, except for a pattern type (see `pattern_type`).
        let mut base = None;
        if kd == k::TY_MACRO
            && let Some(roots) = self.exp_roots(old)
        {
            if !self.is_pattern_type(exp) {
                for r in roots {
                    self.item(r, parent, queue);
                }
                return;
            }
            if !self.in_impl_header(parent) {
                base = roots.first().copied();
            }
        }
        let new = self.rows.len() as u32;
        self.rows.push([a.head[i], parent, 0, a.tok_lo[i], a.tok_hi[i], a.payload[i], old, 0]);
        if let Some(b) = base {
            self.item(b, new, queue);
        }
        if self.want[i >> 6] >> (i & 63) & 1 != 0 {
            self.decls.push((old, new));
        }
        if (k::MOD..=k::MACRO2).contains(&kd) && kd != k::FILE {
            self.items += 1;
        }
        if matches!(kd, k::FN_BODY | concorde_syntax::ast::CONST_INIT)
            && let Some(&root) = ex.body_root.get(&old)
        {
            // The parsed body replaces whatever the leaf held (an initializer parsed in place).
            self.bodies += 1;
            self.leaves.push(new);
            self.body(root, new);
        } else {
            self.children(a.children(i), new);
        }
        self.rows[new as usize][2] = self.rows.len() as u32 - new;
        // Derives: the impls follow the item, as siblings.
        if exp != NONE && ex.expansions[exp as usize].macro_id == NONE {
            queue.push(Reverse((self.rank[exp as usize], exp)));
        }
    }
}

/// Emits one file's subtree on the calling worker, into its reused scratch rows.
fn emit<'a>(c: &(&'a Expander, &'a [u32], &'a [u32], &'a [u64]), ld: &Loaded, fi: u32) -> Cx<'a> {
    let (ex, exp_at, rank, want) = *c;
    let mut rows = SCRATCH.with(|s| std::mem::take(&mut *s.borrow_mut()));
    rows.clear();
    let mut cx = Cx { ex, exp_at, rank, want, rows, decls: vec![], dead: 0, items: 0, bodies: 0, leaves: vec![] };
    let root = ld.file_node[fi as usize];
    let i = root as usize;
    let a = &ex.arena;
    cx.rows.push([a.head[i], NONE, 0, a.tok_lo[i], a.tok_hi[i], a.payload[i], root, 0]);
    cx.children(a.children(i), 0);
    cx.rows[0][2] = cx.rows.len() as u32;
    cx
}

/// Builds the merged arena of everything `ex` expanded, into `cols` (`cap >= ex.arena.len()`). `ld` gives the
/// files (their order and crates). Two parallel passes over the files: the first counts the nodes of each file's
/// subtree, the second emits them again straight into their final place (so no big intermediate arrays are made and
/// faulted in), applying `cfg_attr` to each row on the way.
pub fn splice(ex: &Expander, ld: &Loaded, map: &CrateMap, mut cols: Cols) -> (Merged, Cols) {
    let n_old = ex.arena.len();
    assert!(cols.cap() >= n_old, "splice: columns smaller than the expander's arena");
    // The expansion order on a thread of its own while this one fills the flat table (about 2 and 1 ms).
    let (rank, exp_at) = std::thread::scope(|s| {
        let h = s.spawn(|| ranks(ex));
        let mut exp_at = vec![NONE; n_old];
        for (&node, &e) in &ex.exp_of {
            exp_at[node as usize] = e;
        }
        (h.join().expect("splice: ranks thread panicked"), exp_at)
    });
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
        if ex.dead[root as usize] != 0 {
            continue;
        }
        by_crate[c as usize].push(fi as u32);
    }
    let order: Vec<(usize, u32)> =
        by_crate.iter().enumerate().flat_map(|(c, fs)| fs.iter().map(move |&f| (c, f))).collect();
    // The `mod name;` nodes that module files hang under, and the definitions of opaque macros.
    let mut want = vec![0u64; n_old.div_ceil(64)];
    let opaque: Vec<u32> = ex.macros.iter().filter(|m| m.opaque && m.def_node != NONE).map(|m| m.def_node).collect();
    for &d in &opaque {
        let d = d as usize;
        if d < n_old {
            want[d >> 6] |= 1 << (d & 63);
        }
    }
    for &(_, fi) in &order {
        if !f_is_root(ld, fi) {
            let d = ex.arena.parent[ld.file_node[fi as usize] as usize] as usize;
            want[d >> 6] |= 1 << (d & 63);
        }
    }
    let shared = (ex, &exp_at[..], &rank[..], &want[..]);
    // Biggest files first (by the loaded size; expansions only add to it).
    let mut by_size: Vec<usize> = (0..order.len()).collect();
    by_size.sort_by_key(|&j| Reverse(ex.arena.size[ld.file_node[order[j].1 as usize] as usize]));
    // Pass 1: counts.
    let counts: Vec<AtomicU32> = order.iter().map(|_| AtomicU32::new(0)).collect();
    let deads: Vec<AtomicUsize> = order.iter().map(|_| AtomicUsize::new(0)).collect();
    let n_bodies = AtomicUsize::new(0);
    let tasks: Vec<upload::Task> = by_size
        .iter()
        .map(|&j| {
            let fi = order[j].1;
            let (count, dead, bodies) = (&counts[j], &deads[j], &n_bodies);
            Box::new(move || {
                let cx = emit(&shared, ld, fi);
                count.store(cx.rows.len() as u32, Ordering::Relaxed);
                dead.store(cx.dead, Ordering::Relaxed);
                bodies.fetch_add(cx.bodies, Ordering::Relaxed);
                SCRATCH.with(|s| *s.borrow_mut() = cx.rows);
            }) as upload::Task
        })
        .collect();
    upload::par(tasks);
    let mut base = Vec::with_capacity(order.len());
    let mut total = 0u32;
    for c in &counts {
        base.push(total);
        total += c.load(Ordering::Relaxed);
    }
    // Pass 2: emit and place.
    let mut old = Vec::<u32>::with_capacity(total as usize);
    let decls: Vec<Mutex<Vec<(u32, u32)>>> = order.iter().map(|_| Mutex::new(vec![])).collect();
    let leaves: Vec<Mutex<Vec<u32>>> = order.iter().map(|_| Mutex::new(vec![])).collect();
    let cfg_attr: Mutex<CfgAttrStats> = Mutex::new(CfgAttrStats::default());
    let head_cap = AtomicUsize::new(0);
    {
        let dst: [Dst<u32>; 8] = [
            Dst(cols.head.as_mut_slice().as_mut_ptr()),
            Dst(cols.parent.as_mut_slice().as_mut_ptr()),
            Dst(cols.size.as_mut_slice().as_mut_ptr()),
            Dst(cols.tok_lo.as_mut_slice().as_mut_ptr()),
            Dst(cols.tok_hi.as_mut_slice().as_mut_ptr()),
            Dst(cols.payload.as_mut_slice().as_mut_ptr()),
            Dst(old.as_mut_ptr()),
            Dst(cols.flags.as_mut_slice().as_mut_ptr()),
        ];
        let tasks: Vec<upload::Task> = by_size
            .iter()
            .map(|&j| {
                let (c, fi, b, slot, want_n) = (order[j].0, order[j].1, base[j], &decls[j], &counts[j]);
                let leaf_slot = &leaves[j];
                let (cfg_attr, head_cap) = (&cfg_attr, &head_cap);
                Box::new(move || {
                    let dst = dst;
                    let mut cx = emit(&shared, ld, fi);
                    assert_eq!(cx.rows.len() as u32, want_n.load(Ordering::Relaxed), "splice: passes disagree");
                    let mut st = CfgAttrStats::default();
                    for r in cx.rows.iter_mut() {
                        let [head, _, _, tok_lo, tok_hi, payload, _, _] = r;
                        cfgattr::row(ex, c, *head, *tok_hi, payload, tok_lo, &mut st);
                    }
                    cfg_attr.lock().unwrap().add(&st);
                    head_cap.fetch_add(head_paths(&cx.rows, &cx.leaves), Ordering::Relaxed);
                    for (j, r) in cx.rows.iter().enumerate() {
                        let at = b as usize + j;
                        // SAFETY: files cover disjoint ranges `[b, b + rows)` of the columns (sized by pass 1).
                        unsafe {
                            *dst[0].0.add(at) = r[0];
                            *dst[1].0.add(at) = if r[1] == NONE { NONE } else { r[1] + b };
                            for c in 2..8 {
                                *dst[c].0.add(at) = r[c];
                            }
                        }
                    }
                    *slot.lock().unwrap() = cx.decls.iter().map(|&(o, l)| (o, l + b)).collect();
                    *leaf_slot.lock().unwrap() = cx.leaves.iter().map(|&l| l + b).collect();
                    SCRATCH.with(|s| *s.borrow_mut() = cx.rows);
                }) as upload::Task
            })
            .collect();
        upload::par(tasks);
        // SAFETY: every element below `total` was written (`par` returned).
        unsafe { old.set_len(total as usize) };
    }
    let n = total as usize;
    for c in [
        &mut cols.head,
        &mut cols.parent,
        &mut cols.size,
        &mut cols.tok_lo,
        &mut cols.tok_hi,
        &mut cols.payload,
        &mut cols.flags,
    ] {
        c.truncate(n);
    }
    let decl_new: HashMap<u32, u32> = decls.into_iter().flat_map(|m| m.into_inner().unwrap()).collect();
    let opaque_defs: HashMap<u32, u32> = opaque.iter().filter_map(|o| decl_new.get(o).map(|&n| (*o, n))).collect();
    let cfg_attr = cfg_attr.into_inner().unwrap();
    let bodies = n_bodies.into_inner() > 0;
    // Files are placed in `order`, and the leaves of one file are in row order: the list is sorted.
    let body_leaves: Vec<u32> = leaves.into_iter().flat_map(|m| m.into_inner().unwrap()).collect();
    let mut m = Merged {
        n,
        old,
        range: vec![],
        root: vec![],
        files: vec![],
        mod_files: vec![],
        n_dead_dropped: 0,
        cfg_attr,
        bodies,
        body_leaves,
        head_cap: head_cap.into_inner(),
        opaque_defs,
    };
    // Crate ranges, roots, files, `mod name;` links.
    let (mut pi, mut end) = (0, 0u32);
    for c in 0..map.to_load.len() {
        let lo = end;
        while pi < order.len() && order[pi].0 == c {
            let (fi, b) = (order[pi].1, base[pi]);
            end = if pi + 1 < order.len() { base[pi + 1] } else { total };
            m.n_dead_dropped += deads[pi].load(Ordering::Relaxed);
            m.files.push((b, fi));
            if f_is_root(ld, fi) {
                m.root.push(b);
            } else if let Some(&decl) = decl_new.get(&ex.arena.parent[ld.file_node[fi as usize] as usize]) {
                m.mod_files.push(ModFile { decl_node: decl, file_node: b });
            }
            pi += 1;
        }
        m.range.push((lo, end));
    }
    (m, cols)
}

/// The type paths and trait bounds of one file's rows that lie under one of its body `leaves` (ascending row numbers)
/// and are not flagged `NOT_HEADER`: every record the header pass can write for the file's bodies is one of them (its
/// walk visits the nodes of each body once and counts such nodes only).
fn head_paths(rows: &[Row], leaves: &[u32]) -> usize {
    use concorde_syntax::ast::{TRAIT_BOUND, TY_PATH};
    let (mut n, mut next, mut end) = (0, 0, 0);
    for (j, r) in rows.iter().enumerate() {
        while next < leaves.len() && leaves[next] as usize <= j {
            let l = leaves[next] as usize;
            end = end.max(l + rows[l][2] as usize);
            next += 1;
        }
        let kd = (r[0] & 0xFFFF) as u16;
        if j < end && r[7] & flag::NOT_HEADER == 0 && (kd == TY_PATH || kd == TRAIT_BOUND) {
            n += 1;
        }
    }
    n
}

fn f_is_root(ld: &Loaded, fi: u32) -> bool {
    ld.files[fi as usize].kind == FileKind::Root
}
