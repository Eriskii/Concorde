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
mod check;
mod cols;
mod deleg;
mod order;
mod place;
mod types;

pub use cols::{BgDrop, Cols, Merged, Prefault, local_rules};

use check::{find_unsupported, nested, unsupported};
use order::ranks;
use place::{F_DIRTY, F_EXP, dirty_marks, head_paths, place};

use crate::adapt::CrateMap;
use crate::cfgattr::CfgAttrStats;
use crate::upload::Dst;
use concorde_cpu::FxMap;
use concorde_expand::arena::{NONE, k};
use concorde_expand::driver::Expander;
use concorde_load::Loaded;
use concorde_load::output::FileKind;
use concorde_resolve::ModFile;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

/// Per-node flags the splice records besides the arena (`Cols::flags`).
pub mod flag {
    /// A body node whose subtree holds no item: the type stage skips it (it lowers item headers only).
    pub const NOT_HEADER: u32 = 1;
    /// No `TY_PATH`/`TRAIT_BOUND` in this subtree's header walk (nested bodies and `NOT_HEADER` subtrees excluded);
    /// the resolver's header count/paths skip the subtree whole. Bit 0 remains the type stage's `dead` flag.
    pub const NO_HEAD_PATH: u32 = 2;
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
    /// Position of each expansion in rustc's queue.
    rank: &'a [u32],
    /// Bit per old node: a `mod name;` declaration some loaded file stands for (its new number is wanted).
    want: &'a [u64],
    /// Per old node: `F_DIRTY` (subtree must be walked) and `F_EXP` (node has an entry in `ex.exp_of`).
    dirty: &'a [AtomicU8],
    rows: Vec<Row>,
    /// Nodes emitted so far (the next local node number).
    n: u32,
    /// Whether the currently open ancestor chain is inside an `impl` header (generics/trait/self type, before
    /// `ITEM_LIST`), tracked on the recursion stack instead of storing per-row local offsets (`types.rs`).
    in_impl_hdr: bool,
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
    #[inline]
    fn push(&mut self, row: Row) -> (usize, u32) {
        let (ri, local) = (self.rows.len(), self.n);
        self.n += row[8];
        self.rows.push(row);
        (ri, local)
    }

    /// Whether old node `i`'s subtree must be walked (else it is emitted as one run, `run`).
    #[inline]
    fn is_dirty(&self, i: u32) -> bool {
        self.dirty[i as usize].load(Ordering::Relaxed) & F_DIRTY != 0
    }

    /// Expansion index of old node `i`, or `NONE` (gated by `F_EXP` in `dirty` so 99.6% of nodes skip the hash probe).
    #[inline]
    pub(super) fn exp_of(&self, i: u32) -> u32 {
        if self.dirty[i as usize].load(Ordering::Relaxed) & F_EXP == 0 {
            NONE
        } else {
            self.ex.exp_of.get(&i).copied().unwrap_or(NONE)
        }
    }

    /// Emits the clean subtree of old node `i` under `parent` as one run, its nodes flagged `flags`.
    #[inline]
    fn run(&mut self, i: u32, parent: u32, flags: u32) {
        let a = &self.ex.arena;
        let iu = i as usize;
        let len = a.size[iu];
        self.push([a.head[iu], parent, len, a.tok_lo[iu], a.tok_hi[iu], a.payload[iu], i, flags, len]);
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
        let exp = self.exp_of(old);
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
            && let Some(mut roots) = self.exp_roots(old)
        {
            if !self.is_pattern_type(exp) {
                for r in roots {
                    self.item(r, parent, queue);
                }
                return;
            }
            if !self.in_impl_header() {
                base = roots.next();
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
        let prev_impl_hdr = self.in_impl_hdr;
        let rk = (head & 0xFFFF) as u16;
        if rk == k::IMPL {
            self.in_impl_hdr = true;
        } else if (k::MOD..=k::MACRO2).contains(&rk) || rk == k::ITEM_LIST || (k::FN_BODY..=94).contains(&rk) {
            self.in_impl_hdr = false;
        }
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
        self.in_impl_hdr = prev_impl_hdr;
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

type Shared<'a> = (&'a Expander, &'a [u32], &'a [u64], &'a [AtomicU8], &'a deleg::Globs);

/// Walks one file's subtree on the calling worker.
fn emit(c: &Shared<'_>, ld: &Loaded, fi: u32) -> Walked {
    let (ex, rank, want, dirty, globs) = *c;
    let root = ld.file_node[fi as usize];
    let i = root as usize;
    let a = &ex.arena;
    let est = (a.size[i] as usize / 16).clamp(16, 4096);
    let (rows, decls, leaves) = (Vec::with_capacity(est), vec![], vec![]);
    let (n, in_impl_hdr, dead, items, bodies, glob_err) = (0, false, 0, 0, 0, NONE);
    let mut cx = Cx { ex, rank, want, dirty, rows, n, in_impl_hdr, decls, dead, items, bodies, leaves, globs, glob_err };
    cx.push([a.head[i], NONE, 0, a.tok_lo[i], a.tok_hi[i], a.payload[i], root, 0, 1]);
    // A crate root's own expansion (the test harness, `Expander::expand_test_harness`): its items after the root's.
    let exp = cx.exp_of(root);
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
    // Allocate `old` up front and prefault its pages on one normal-QoS thread across BOTH `(ranks + dirty_marks)` and
    // Pass 1 (~3.5 ms of overlap), so Pass 2 never stalls waiting on page faults or contends on XNU's `vm_map` lock.
    let mut old = Vec::<u32>::with_capacity(n_old);
    let (order, want, opaque, local, dirty, rank, by_size, walked) = std::thread::scope(|s| {
        let caps = concorde_cpu::Capabilities::global();
        if n_old >= (1 << 18) && !concorde_cpu::is_beside() && !(caps.pinned && caps.cpu_threads <= 2) {
            let old_addr = old.as_mut_ptr() as usize;
            let touch_len = if limit.is_some() { n_old * 2 / 3 } else { n_old * 7 / 8 };
            s.spawn(move || {
                let step = (concorde_cpu::page_size() / std::mem::size_of::<u32>()).max(1);
                let ptr = old_addr as *mut u32;
                for idx in (0..touch_len).step_by(step) {
                    // SAFETY: `idx < touch_len <= old.capacity()` and nothing reads/writes `old` until Pass 2 (after scope).
                    unsafe { std::ptr::write_volatile(ptr.add(idx), 0) };
                }
            });
        }
        // The expansion order (`ranks`, about 1 ms on its threads) beside the dirty/expanded marks (`dirty_marks`, on
        // the expander's pool), the files, and the nodes the walk keeps: pass 1 needs them all. On 1-thread pinned
        // builds, run `ranks` inline to avoid an extra OS thread spawn and context switch.
        let inline_ranks = caps.pinned && caps.cpu_threads <= 1;
        let h = (!inline_ranks).then(|| s.spawn(|| ranks(ex)));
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
            dirty_marks(ex)
        };
        let rank = match h {
            Some(h) => h.join().expect("splice: ranks thread panicked"),
            None => ranks(ex),
        };
        let globs = deleg::Globs::new(ex, any_glob);
        let shared = (ex, &rank[..], &want[..], &dirty[..], &globs);
        // Biggest files first (by the loaded size; expansions only add to it).
        let mut by_size: Vec<usize> = (0..order.len()).collect();
        by_size.sort_unstable_by_key(|&j| Reverse(ex.arena.size[ld.file_node[order[j].1 as usize] as usize]));
        // Pass 1: every file walked (clean subtrees taken as runs, `dirty`), its rows kept in disjoint lock-free slots.
        let mut walked: Vec<Option<Walked>> = (0..order.len()).map(|_| None).collect();
        let walked_ptr = Dst(walked.as_mut_ptr());
        ex.pool.for_each_claimed(by_size.len(), 0, |k| {
            let j = by_size[k];
            let w = emit(&shared, ld, order[j].1);
            // SAFETY: `by_size` is a permutation of `0..order.len()` and each `k` is claimed once, so slot `j` is unique.
            unsafe { walked_ptr.write(j, Some(w)) };
        });
        let walked: Vec<Walked> = walked.into_iter().map(|w| w.expect("every file walked")).collect();
        (order, want, opaque, local, dirty, rank, by_size, walked)
    });
    let loc_str = |o: usize| {
        ex.arena
            .tok_lo
            .get(o)
            .and_then(|&t| ex.locate(t as usize))
            .map_or(String::new(), |(p, l, c)| format!(" at {}:{l}:{c}", p.display()))
    };
    if let Some(g) = walked.iter().map(|w| w.glob_err).filter(|&g| g != NONE).min() {
        return Err(format!("unsupported: glob fn delegation whose trait is not found by its name{}", loc_str(g as usize)));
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
    if old.capacity() < total as usize {
        old.reserve(total as usize);
    }
    // Re-sort Pass 2 by actual post-expansion node count (`walked[j].n`) so macro-expanded files start first instead
    // of becoming tail stragglers after being scheduled by their tiny pre-expansion file size.
    let mut by_size = by_size;
    by_size.sort_unstable_by_key(|&j| Reverse(walked[j].n));
    // Pass 2: every file's rows and runs written in place.
    let cfg_attr: Mutex<CfgAttrStats> = Mutex::new(CfgAttrStats::default());
    let head_cap = AtomicUsize::new(0);
    let mut head_leaves_per_file: Vec<Vec<u32>> = vec![Vec::new(); order.len()];
    let head_leaves_ptr = Dst(head_leaves_per_file.as_mut_ptr());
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
        ex.pool.for_each_claimed(by_size.len(), 0, |k| {
            let j = by_size[k];
            let (c, b, w) = (order[j].0, base[j], &walked[j]);
            // SAFETY: files cover disjoint ranges `[b, b + w.n)` of the columns (sized by pass 1).
            let (st, any_pin) = unsafe { place(ex, c, w, b, &dst) };
            if st.seen > 0 {
                cfg_attr.lock().unwrap().add(&st);
            }
            // SAFETY: as above; the range was just written.
            let (head, parent, size, flags) = unsafe {
                let at = |c: usize| std::slice::from_raw_parts(dst[c].0.add(b as usize), w.n as usize);
                let flags = std::slice::from_raw_parts_mut(dst[7].0.add(b as usize), w.n as usize);
                (at(0), at(1), at(2), flags)
            };
            if let Err(at) = nested(parent, size, b) {
                bad.fetch_min(b as usize + at, Ordering::Relaxed);
                return;
            }
            if any_pin && let Some(at) = find_unsupported(head, parent, b as usize) {
                unsup.fetch_min(b as usize + at, Ordering::Relaxed);
            }
            let (hc, hl) = head_paths(head, size, flags, &w.leaves, b);
            if hc > 0 {
                head_cap.fetch_add(hc, Ordering::Relaxed);
                // SAFETY: `by_size` is a permutation of `0..order.len()`, so slot `j` is uniquely owned.
                unsafe { head_leaves_ptr.write(j, hl) };
            }
        });
        // SAFETY: every element below `total` was written (`for_each_claimed` returned).
        unsafe { old.set_len(total as usize) };
    }
    let bad = bad.into_inner();
    if bad != usize::MAX {
        let o = old[bad] as usize;
        return Err(format!("splice: node {bad} (kind {}) does not nest in its parent{}", ex.arena.kind(o), loc_str(o)));
    }
    let unsup = unsup.into_inner();
    if unsup != usize::MAX {
        let o = old[unsup] as usize;
        let what =
            unsupported(ex.arena.head[o]).unwrap_or("pin ergonomics (`&pin mut T` / `&pin const T` in a signature)");
        return Err(format!("unsupported: {what}{}", loc_str(o)));
    }
    let deads: Vec<usize> = walked.iter().map(|w| w.dead).collect();
    let total_decls: usize = walked.iter().map(|w| w.decls.len()).sum();
    let total_leaves: usize = walked.iter().map(|w| w.leaves.len()).sum();
    let mut decl_new: FxMap<u32, u32> = FxMap::with_capacity_and_hasher(total_decls, Default::default());
    // Files are placed in `order`, and the leaves of one file are in row order: the list is sorted.
    let mut body_leaves: Vec<u32> = Vec::with_capacity(total_leaves);
    let total_head_leaves: usize = head_leaves_per_file.iter().map(Vec::len).sum();
    let mut head_leaves: Vec<u32> = Vec::with_capacity(total_head_leaves);
    for ((w, &b), hl) in walked.iter().zip(&base).zip(head_leaves_per_file) {
        for &(o, l) in &w.decls {
            decl_new.insert(o, l + b);
        }
        body_leaves.extend(w.leaves.iter().map(|&l| l + b));
        head_leaves.extend(hl);
    }
    let bg_drop = if n_old >= (1 << 18) && !concorde_cpu::is_beside() {
        BgDrop::new(Some(std::thread::spawn(move || {
            concorde_cpu::Qos::Utility.set_current();
            drop((walked, dirty, rank, want));
        })))
    } else {
        drop(walked);
        BgDrop::default()
    };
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
    let opaque_defs: FxMap<u32, u32> = opaque.iter().filter_map(|o| decl_new.get(o).map(|&n| (*o, n))).collect();
    let local_rules_defs: FxMap<u32, u32> = local.iter().filter_map(|o| decl_new.get(o).map(|&n| (*o, n))).collect();
    let cfg_attr = cfg_attr.into_inner().unwrap();
    let bodies = n_bodies > 0;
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
        head_leaves,
        head_cap: head_cap.into_inner(),
        opaque_defs,
        local_rules: local,
        local_rules_defs,
        bg_drop,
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

fn f_is_root(ld: &Loaded, fi: u32) -> bool {
    ld.files[fi as usize].kind == FileKind::Root
}
