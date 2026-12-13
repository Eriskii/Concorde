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
mod deleg;
mod order;
mod place;
mod types;

use order::ranks;
use place::{dirty, head_paths, place};

use crate::adapt::CrateMap;
use crate::cfgattr::CfgAttrStats;
use crate::upload::{self, Dst};
use concorde_expand::arena::{NONE, k};
use concorde_expand::driver::Expander;
use concorde_gpu::{GpuBuffer, MetalContext};
use concorde_load::Loaded;
use concorde_load::output::FileKind;
use concorde_resolve::ModFile;
use concorde_cpu::FxMap;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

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
            upload::touch(c.as_mut_slice(), n);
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
    pub opaque_defs: FxMap<u32, u32>,
    /// New node of the definition of every `macro_rules!` declared inside a body that was emitted (`local_rules`;
    /// `inputs::ctx_tables`: where such a macro's body sees the locals).
    pub local_rules_defs: FxMap<u32, u32>,
}

/// The definitions (expander nodes) of the `macro_rules!` declared inside a body (`FN_BODY`, `CONST_INIT`): their
/// expansions see the locals in scope where they are declared (`inputs::ctx_tables`). Each walk up is bounded by the
/// arena size.
pub fn local_rules(ex: &Expander) -> Vec<u32> {
    let a = &ex.arena;
    let in_body = |node: u32| {
        let mut p = a.parent[node as usize];
        for _ in 0..a.len() {
            if p == NONE {
                return false;
            }
            if matches!(a.kind(p as usize), k::FN_BODY | concorde_syntax::ast::CONST_INIT) {
                return true;
            }
            p = a.parent[p as usize];
        }
        false
    };
    ex.macros
        .iter()
        .filter(|mi| mi.def_node != NONE && a.kind(mi.def_node as usize) == k::MACRO_RULES && in_body(mi.def_node))
        .map(|mi| mi.def_node)
        .collect()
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

/// `[head, parent, size, tok_lo, tok_hi, payload, old node, flag::*, len]` of what a file's walk emits: a node (`len`
/// 1), or a run of `len` old nodes copied as they are (`old..old + len`, the subtree of `old`, which holds no node the
/// walk would change: `dirty`), described by its first node (`head` may differ from the old node's: `body.rs`); the
/// others keep their old fields with their parents moved by the run's offset and the run's flags. `parent` and the node
/// numbers are local to the file's subtree until it is placed.
type Row = [u32; 9];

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
    /// Per old node, whether its subtree must be walked (`dirty`); a clean one is emitted as one run.
    dirty: &'a [AtomicU8],
    rows: Vec<Row>,
    /// Nodes emitted so far (the next local node number), and the local number of each row.
    n: u32,
    locals: Vec<u32>,
    /// `(old, local)` of the wanted nodes emitted.
    decls: Vec<(u32, u32)>,
    dead: usize,
    /// Item nodes emitted so far (`body.rs` tells item-free body subtrees by it).
    items: usize,
    /// Bodies emitted, and their leaves (local row numbers).
    bodies: usize,
    leaves: Vec<u32>,
    /// The traits glob delegations name (`deleg.rs`), and the first glob whose trait was not found.
    globs: &'a deleg::Globs,
    glob_err: u32,
}

/// `(rank, expansion)`: rustc's expansion queue order (see `ranks`).
type Queue = BinaryHeap<Reverse<(u32, u32)>>;

impl Cx<'_> {
    /// Appends a row; returns its index and its local node number.
    fn push(&mut self, row: Row) -> (usize, u32) {
        let (ri, local) = (self.rows.len(), self.n);
        self.n += row[8];
        self.locals.push(local);
        self.rows.push(row);
        (ri, local)
    }

    /// Whether old node `i`'s subtree must be walked (else it is emitted as one run, `run`).
    fn is_dirty(&self, i: u32) -> bool {
        self.dirty[i as usize].load(Ordering::Relaxed) != 0
    }

    /// Emits the clean subtree of old node `i` under `parent` as one run, its nodes flagged `flags`.
    fn run(&mut self, i: u32, parent: u32, flags: u32) {
        let a = &self.ex.arena;
        let iu = i as usize;
        let len = a.size[iu];
        self.push([a.head[iu], parent, len, a.tok_lo[iu], a.tok_hi[iu], a.payload[iu], i, flags, len]);
    }

    /// The row of local node `local` (a node the walk emitted on its own: every parent is one).
    pub(super) fn row_at(&self, local: u32) -> usize {
        self.locals.partition_point(|&l| l < local)
    }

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
        if !self.is_dirty(old) {
            self.run(old, parent, 0);
            return;
        }
        let kd = ex.arena.kind(old as usize);
        let exp = self.exp_at[old as usize];
        // An expanded call, or an item an attribute macro replaced (its expansion has the macro's id; a derive's has
        // none): the output follows in the call's place.
        if exp != NONE
            && (kd == k::MACRO_CALL
                || ((k::MOD..=k::MACRO2).contains(&kd)
                    && kd != k::FILE
                    && ex.expansions[exp as usize].macro_id != NONE))
        {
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
        // A delegated fn is an `FN` (`deleg.rs`).
        let (mut head, payload) = deleg::as_fn(ex, old).unwrap_or((a.head[i], a.payload[i]));
        // A `mod name;` a macro wrote, whose file the expander parsed (`Expander::mod_root`): an inline module here.
        let mod_file = if kd == k::MOD { ex.mod_root.get(&old).copied() } else { None };
        if mod_file.is_some() {
            head |= concorde_syntax::ast::F_INLINE << 16;
        }
        let (ri, new) = self.push([head, parent, 0, a.tok_lo[i], a.tok_hi[i], payload, old, 0, 1]);
        if let Some(b) = base {
            self.item(b, new, queue);
        }
        if self.want[i >> 6] >> (i & 63) & 1 != 0 {
            self.decls.push((old, new));
        }
        if ((k::MOD..=k::MACRO2).contains(&kd) && kd != k::FILE) || deleg::is_reuse(kd) {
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
        if let Some(root) = mod_file {
            let r = root as usize;
            let (li, list) = self.push([k::ITEM_LIST as u32, new, 0, a.tok_lo[r], a.tok_hi[r], NONE, root, 0, 1]);
            self.children(a.children(r), list);
            self.rows[li][2] = self.n - list;
        }
        // A glob delegation: an `FN` per fn of its trait (`deleg.rs`), after its own children.
        if deleg::is_glob(ex, i) {
            match self.globs.names(ex, old) {
                Some(names) => {
                    let head = deleg::glob_fn_head(ex, i);
                    for nm in names {
                        self.push([head, new, 1, a.tok_lo[i], a.tok_hi[i], nm, old, 0, 1]);
                        self.items += 1;
                    }
                }
                None => self.glob_err = self.glob_err.min(old),
            }
        }
        self.rows[ri][2] = self.n - new;
        // Derives: the impls follow the item, as siblings (statements made by custom derives on an item among
        // statements follow it there: `body.rs`).
        if exp != NONE && ex.expansions[exp as usize].macro_id == NONE && self.stmt_exp(old).is_none() {
            queue.push(Reverse((self.rank[exp as usize], exp)));
        }
    }
}

/// What the walk of one file gives: its rows, and what it found on the way.
struct Walked {
    rows: Vec<Row>,
    /// Nodes in all.
    n: u32,
    decls: Vec<(u32, u32)>,
    leaves: Vec<u32>,
    dead: usize,
    bodies: usize,
    glob_err: u32,
}

type Shared<'a> = (&'a Expander, &'a [u32], &'a [u32], &'a [u64], &'a [AtomicU8], &'a deleg::Globs);

/// Walks one file's subtree on the calling worker.
fn emit(c: &Shared<'_>, ld: &Loaded, fi: u32) -> Walked {
    let (ex, exp_at, rank, want, dirty, globs) = *c;
    let (rows, locals, decls, leaves) = (vec![], vec![], vec![], vec![]);
    let (n, dead, items, bodies, glob_err) = (0, 0, 0, 0, NONE);
    let mut cx =
        Cx { ex, exp_at, rank, want, dirty, rows, n, locals, decls, dead, items, bodies, leaves, globs, glob_err };
    let root = ld.file_node[fi as usize];
    let i = root as usize;
    let a = &ex.arena;
    cx.push([a.head[i], NONE, 0, a.tok_lo[i], a.tok_hi[i], a.payload[i], root, 0, 1]);
    // A crate root's own expansion (the test harness, `Expander::expand_test_harness`): its items after the root's.
    let exp = exp_at[i];
    let made = (exp != NONE).then(|| ex.expansions[exp as usize].root).filter(|&r| r != NONE);
    cx.children(a.children(i).chain(made.into_iter().flat_map(|r| a.children(r as usize))), 0);
    cx.rows[0][2] = cx.n;
    let (rows, n, decls, leaves, dead, bodies, glob_err) =
        (cx.rows, cx.n, cx.decls, cx.leaves, cx.dead, cx.bodies, cx.glob_err);
    Walked { rows, n, decls, leaves, dead, bodies, glob_err }
}

/// Builds the merged arena of everything `ex` expanded, into `cols` (`cap >= ex.arena.len()`). `ld` gives the
/// files (their order and crates). Two parallel passes over the files: the first counts the nodes of each file's
/// subtree, the second emits them again straight into their final place (so no big intermediate arrays are made and
/// faulted in), applying `cfg_attr` to each row on the way, and checks that every file's nodes nest (`nested`): the
/// later stages, GPU kernels among them, index with these sizes and parents. An expander arena whose subtree sizes are
/// not consistent (a parse error, which the front stops at before this) fails here instead of reaching them.
/// With `limit`, only the crates before that expander id: the host's world of a build that shares its world with its
/// macro host (`run_shared`), whose nodes are the first ones of the whole world's (the crates are emitted in order).
pub fn splice(
    ex: &Expander,
    ld: &Loaded,
    map: &CrateMap,
    mut cols: Cols,
    limit: Option<usize>,
) -> Result<(Merged, Cols), String> {
    let n_crates = limit.unwrap_or(map.to_load.len()).min(map.to_load.len());
    let n_old = ex.arena.len();
    if cols.cap() < n_old {
        return Err(format!("splice: columns of {} for an arena of {n_old}", cols.cap()));
    }
    // The expansion order (`ranks`, about 1 ms on its threads) beside the flat table of expansions, the files, the
    // nodes the walk keeps and the dirty marks (`dirty`, on the expander's pool) here: pass 1 needs them all.
    let ((exp_at, order, want, opaque, local, dirty, any_glob), rank) = std::thread::scope(|s| {
        let h = s.spawn(|| ranks(ex));
        let mut exp_at = vec![NONE; n_old];
        for (&node, &e) in &ex.exp_of {
            exp_at[node as usize] = e;
        }
        // Files by crate, in load order.
        let mut by_crate: Vec<Vec<u32>> = vec![vec![]; n_crates];
        for (fi, f) in ld.files.iter().enumerate() {
            let c = map.to_ex[f.crate_id as usize];
            let root = ld.file_node[fi];
            if c == NONE
                || c as usize >= n_crates
                || root == NONE
                || !matches!(f.kind, FileKind::Root | FileKind::Module)
            {
                continue;
            }
            // A module file the expander never linked (its `mod` is dead or was never reached) is not part of the
            // crate.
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
        let opaque: Vec<u32> =
            ex.macros.iter().filter(|m| m.opaque && m.def_node != NONE).map(|m| m.def_node).collect();
        let local = local_rules(ex);
        for &d in opaque.iter().chain(&local) {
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
        let (dirty, any_glob) = {
            let _span = concorde_cpu::trace::span("splice: dirty");
            dirty(ex, &exp_at)
        };
        let rank = h.join().expect("splice: ranks thread panicked");
        ((exp_at, order, want, opaque, local, dirty, any_glob), rank)
    });
    let globs = deleg::Globs::new(ex, any_glob);
    let shared = (ex, &exp_at[..], &rank[..], &want[..], &dirty[..], &globs);
    // Biggest files first (by the loaded size; expansions only add to it).
    let mut by_size: Vec<usize> = (0..order.len()).collect();
    by_size.sort_by_key(|&j| Reverse(ex.arena.size[ld.file_node[order[j].1 as usize] as usize]));
    // Pass 1: every file walked (clean subtrees taken as runs, `dirty`), its rows kept.
    let walked: Vec<Mutex<Option<Walked>>> = order.iter().map(|_| Mutex::new(None)).collect();
    let tasks: Vec<upload::Task> = by_size
        .iter()
        .map(|&j| {
            let (fi, slot) = (order[j].1, &walked[j]);
            Box::new(move || *slot.lock().unwrap() = Some(emit(&shared, ld, fi))) as upload::Task
        })
        .collect();
    on_pool(&ex.pool, tasks);
    let walked: Vec<Walked> = walked.into_iter().map(|m| m.into_inner().unwrap().expect("every file walked")).collect();
    if let Some(g) = walked.iter().map(|w| w.glob_err).filter(|&g| g != NONE).min() {
        let at = ex.arena.tok_lo.get(g as usize).and_then(|&t| ex.locate(t as usize));
        let at = at.map_or(String::new(), |(p, l, c)| format!(" at {}:{l}:{c}", p.display()));
        return Err(format!("unsupported: glob fn delegation whose trait is not found by its name{at}"));
    }
    let n_bodies: usize = walked.iter().map(|w| w.bodies).sum();
    let mut base = Vec::with_capacity(order.len());
    let mut total = 0u32;
    for w in &walked {
        base.push(total);
        total += w.n;
    }
    // Pass 2 writes `total` rows through raw pointers: more than the columns hold (an arena whose subtree sizes
    // overlap, so a run copies nodes twice) must stop here, not overwrite the heap.
    if total as usize > cols.cap() {
        return Err(format!("splice: {total} nodes for columns of {} (subtree sizes overlap)", cols.cap()));
    }
    // Pass 2: every file's rows and runs written in place.
    let mut old = Vec::<u32>::with_capacity(total as usize);
    let cfg_attr: Mutex<CfgAttrStats> = Mutex::new(CfgAttrStats::default());
    let head_cap = AtomicUsize::new(0);
    // The first node (lowest) of a file whose nodes do not nest.
    let bad = AtomicUsize::new(usize::MAX);
    let unsup = AtomicUsize::new(usize::MAX);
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
                let (c, b, w) = (order[j].0, base[j], &walked[j]);
                let (cfg_attr, head_cap, bad, unsup) = (&cfg_attr, &head_cap, &bad, &unsup);
                Box::new(move || {
                    let dst = dst;
                    // SAFETY: files cover disjoint ranges `[b, b + w.n)` of the columns (sized by pass 1).
                    let st = unsafe { place(ex, c, w, b, &dst) };
                    cfg_attr.lock().unwrap().add(&st);
                    // SAFETY: as above; the range was just written.
                    let (head, parent, size, flags) = unsafe {
                        let at = |c: usize| std::slice::from_raw_parts(dst[c].0.add(b as usize), w.n as usize);
                        (at(0), at(1), at(2), at(7))
                    };
                    if let Err(at) = nested(parent, size, b) {
                        bad.fetch_min(b as usize + at, Ordering::Relaxed);
                        return;
                    }
                    let unsupported_at =
                        |(at, &h): (usize, &u32)| unsupported(h).is_some() || header_pin(head, parent, b as usize, at);
                    if let Some(at) = head.iter().enumerate().position(unsupported_at) {
                        unsup.fetch_min(b as usize + at, Ordering::Relaxed);
                    }
                    head_cap.fetch_add(head_paths(head, size, flags, &w.leaves), Ordering::Relaxed);
                }) as upload::Task
            })
            .collect();
        on_pool(&ex.pool, tasks);
        // SAFETY: every element below `total` was written (`par` returned).
        unsafe { old.set_len(total as usize) };
    }
    let bad = bad.into_inner();
    if bad != usize::MAX {
        let o = old[bad] as usize;
        let at = ex.arena.tok_lo.get(o).and_then(|&t| ex.locate(t as usize));
        let at = at.map_or(String::new(), |(p, l, c)| format!(" at {}:{l}:{c}", p.display()));
        return Err(format!("splice: node {bad} (kind {}) does not nest in its parent{at}", ex.arena.kind(o)));
    }
    let unsup = unsup.into_inner();
    if unsup != usize::MAX {
        let o = old[unsup] as usize;
        let what =
            unsupported(ex.arena.head[o]).unwrap_or("pin ergonomics (`&pin mut T` / `&pin const T` in a signature)");
        let at = ex.arena.tok_lo.get(o).and_then(|&t| ex.locate(t as usize));
        let at = at.map_or(String::new(), |(p, l, c)| format!(" at {}:{l}:{c}", p.display()));
        return Err(format!("unsupported: {what}{at}"));
    }
    let deads: Vec<usize> = walked.iter().map(|w| w.dead).collect();
    let decls: Vec<Vec<(u32, u32)>> =
        walked.iter().zip(&base).map(|(w, &b)| w.decls.iter().map(|&(o, l)| (o, l + b)).collect()).collect();
    let leaves: Vec<Vec<u32>> =
        walked.iter().zip(&base).map(|(w, &b)| w.leaves.iter().map(|&l| l + b).collect()).collect();
    drop(walked);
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
    let decl_new: FxMap<u32, u32> = decls.into_iter().flatten().collect();
    let opaque_defs: FxMap<u32, u32> = opaque.iter().filter_map(|o| decl_new.get(o).map(|&n| (*o, n))).collect();
    let local_rules_defs: FxMap<u32, u32> = local.iter().filter_map(|o| decl_new.get(o).map(|&n| (*o, n))).collect();
    let cfg_attr = cfg_attr.into_inner().unwrap();
    let bodies = n_bodies > 0;
    // Files are placed in `order`, and the leaves of one file are in row order: the list is sorted.
    let body_leaves: Vec<u32> = leaves.into_iter().flatten().collect();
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
        local_rules_defs,
    };
    // Crate ranges, roots, files, `mod name;` links.
    let (mut pi, mut end) = (0, 0u32);
    for c in 0..n_crates {
        let lo = end;
        while pi < order.len() && order[pi].0 == c {
            let (fi, b) = (order[pi].1, base[pi]);
            end = if pi + 1 < order.len() { base[pi + 1] } else { total };
            m.n_dead_dropped += deads[pi];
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
    Ok((m, cols))
}

/// Runs `tasks` on the expander's pool (its threads are idle while the splice runs; spawning threads for each pass
/// cost more).
fn on_pool(pool: &concorde_cpu::Pool, tasks: Vec<upload::Task<'_>>) {
    let slots: Vec<Mutex<Option<upload::Task<'_>>>> = tasks.into_iter().map(|t| Mutex::new(Some(t))).collect();
    pool.for_each_claimed(slots.len(), 0, |i| {
        let t = slots[i].lock().unwrap().take();
        if let Some(t) = t {
            t();
        }
    });
}

/// Checks one file's placed nodes (`parent`, `size` of its range, which starts at node `b`): the root is a root, every
/// node covers itself and lies inside the file, and its parent is the innermost node whose subtree holds it (so
/// subtrees nest and children tile them). The first node that does not, local to the file.
fn nested(parent: &[u32], size: &[u32], b: u32) -> Result<(), usize> {
    let n = size.len();
    if n == 0 {
        return Ok(());
    }
    if parent[0] != NONE || size[0] as usize != n {
        return Err(0);
    }
    // The ends of the open subtrees, innermost last, with their nodes.
    let mut open: Vec<(usize, usize)> = vec![(0, n)];
    for j in 1..n {
        let end = j + size[j] as usize;
        while open.last().is_some_and(|&(_, e)| e <= j) {
            open.pop();
        }
        match open.last() {
            Some(&(p, e)) if size[j] != 0 && end <= e && parent[j] == b + p as u32 => open.push((j, end)),
            _ => return Err(j),
        }
    }
    Ok(())
}

/// Syntax that parses but whose meaning no later stage gives yet: a build with it fails here instead of compiling the
/// program without it (an ignored `reuse` item fell back to a trait's default method).
fn unsupported(head: u32) -> Option<&'static str> {
    use concorde_syntax::ast as k;
    let (kind, flags) = (k::kind_of(head), k::flags_of(head));
    match kind {
        k::SELF_PARAM if flags & k::F_SELF_PIN != 0 => Some("pin ergonomics (`&pin mut self`)"),
        _ => None,
    }
}

/// `&pin mut T` / `&pin const T` where no stage makes it `Pin<&mut T>`: `concorde-check` does in bodies and, through
/// references and parentheses only, in a fn's parameter and return types (`prep/pin_sig.rs`); the header kernels lower
/// it as the plain reference elsewhere (a field, an alias, a generic argument). `at` and `parent` are local to a file
/// placed at `base`.
fn header_pin(head: &[u32], parent: &[u32], base: usize, at: usize) -> bool {
    use concorde_syntax::ast as k;
    if k::kind_of(head[at]) != k::TY_REF || k::flags_of(head[at]) & k::F_TY_PIN == 0 {
        return false;
    }
    let mut i = at;
    // Whether only references and parentheses lie between the pinned reference and the node reached.
    let mut plain = true;
    // Up to the item or the statement / expression the type is in (bounded by the arena's depth).
    for _ in 0..head.len() {
        let p = parent[i];
        if p == u32::MAX || (p as usize) < base || p as usize - base >= head.len() {
            return true;
        }
        i = p as usize - base;
        match k::kind_of(head[i]) {
            k::FN_BODY | k::CONST_INIT | k::STMT_LET..=k::E_USE => return false,
            k::TY_REF | k::TY_PAREN => {}
            // A parameter's type (`PARAM` under `PARAMS` under the `FN`), or the return type (a child of the `FN`).
            k::PARAM => {
                let params = (parent[i] as usize).checked_sub(base).filter(|&x| x < head.len());
                let fn_ = params.and_then(|x| (parent[x] as usize).checked_sub(base)).filter(|&x| x < head.len());
                if params.is_some_and(|x| k::kind_of(head[x]) == k::PARAMS)
                    && fn_.is_some_and(|x| k::kind_of(head[x]) == k::FN)
                {
                    return !plain;
                }
                // A closure's parameter: the walk reaches the closure (a body).
            }
            k::FN => return !plain,
            kd if kd <= k::MACRO2 || kd == k::REUSE => return true,
            _ => plain = false,
        }
    }
    true
}

fn f_is_root(ld: &Loaded, fi: u32) -> bool {
    ld.files[fi as usize].kind == FileKind::Root
}

#[cfg(test)]
mod tests {
    use super::{NONE, nested};

    #[test]
    fn nesting_is_checked() {
        // FILE(a(b, c), d) at node 10: parents are global, sizes local.
        let (parent, size) = ([NONE, 10, 11, 11, 10], [5, 3, 1, 1, 1]);
        assert_eq!(nested(&parent, &size, 10), Ok(()));
        // A root that is not one, or does not cover the file.
        assert_eq!(nested(&[0, 10, 11, 11, 10], &size, 10), Err(0));
        assert_eq!(nested(&parent, &[4, 3, 1, 1, 1], 10), Err(0));
        // An empty subtree (a node a failed parse left open), one past its parent's end, a child that names the
        // wrong one of its ancestors, and a parent after the node.
        assert_eq!(nested(&parent, &[5, 3, 0, 1, 1], 10), Err(2));
        assert_eq!(nested(&parent, &[5, 3, 1, 2, 1], 10), Err(3));
        assert_eq!(nested(&[NONE, 10, 11, 10, 10], &size, 10), Err(3));
        assert_eq!(nested(&[NONE, 10, 13, 11, 10], &size, 10), Err(2));
        // A size of -1 (u32::MAX).
        assert_eq!(nested(&parent, &[5, 3, 1, u32::MAX, 1], 10), Err(3));
    }
}
