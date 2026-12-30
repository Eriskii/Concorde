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

pub use cols::{BgDrop, Cols, Merged, Prefault, local_rules, local_rules_from};

use check::{find_unsupported, nested, unsupported};
use order::{ranks, ranks_from};
use place::{F_DIRTY, F_EXP, dirty_marks, dirty_marks_range, head_paths, place};

use crate::adapt::CrateMap;
use crate::cfgattr::CfgAttrStats;
use crate::upload::Dst;
use concorde_expand::arena::{NONE, k};
use concorde_expand::driver::Expander;
use concorde_load::Loaded;
use concorde_load::elastic_hash::FunnelMap;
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
    /// Position of each expansion in rustc's queue (indexed by `exp - rank_base`).
    rank: &'a [u32],
    rank_base: usize,
    /// Bit per old node (indexed by `node - want_base`): a `mod name;` declaration or macro def wanted.
    want: &'a [u64],
    want_base: usize,
    /// Per old node (indexed by `node - dirty_base`): `F_DIRTY` and `F_EXP`.
    dirty: &'a [AtomicU8],
    dirty_base: usize,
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

/// `(rank, expansion)`: rustc's expansion queue order (see `ranks`), storing 0 or 1 queued expansion inline
/// without heap allocation (`~90%+` of parent containers expand at most one macro/derive at a time) and promoting
/// transparently to a `BinaryHeap` when `>= 2` expansions are simultaneously pending.
enum Queue {
    Empty,
    One(Reverse<(u32, u32)>),
    Many(BinaryHeap<Reverse<(u32, u32)>>),
}

impl Queue {
    #[inline]
    fn new() -> Self {
        Queue::Empty
    }

    #[inline]
    fn push(&mut self, item: Reverse<(u32, u32)>) {
        match self {
            Queue::Empty => *self = Queue::One(item),
            Queue::One(prev) => {
                let first = *prev;
                let mut h = BinaryHeap::with_capacity(4);
                h.push(first);
                h.push(item);
                *self = Queue::Many(h);
            }
            Queue::Many(h) => h.push(item),
        }
    }

    #[inline]
    fn pop(&mut self) -> Option<Reverse<(u32, u32)>> {
        match self {
            Queue::Empty => None,
            Queue::One(item) => {
                let v = *item;
                *self = Queue::Empty;
                Some(v)
            }
            Queue::Many(h) => h.pop(),
        }
    }
}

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
        self.dirty[i as usize - self.dirty_base].load(Ordering::Relaxed) & F_DIRTY != 0
    }

    /// Expansion index of old node `i`, or `NONE` (gated by `F_EXP` in `dirty` so 99.6% of nodes skip the hash probe).
    #[inline]
    pub(super) fn exp_of(&self, i: u32) -> u32 {
        if self.dirty[i as usize - self.dirty_base].load(Ordering::Relaxed) & F_EXP == 0 {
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
            queue.push(Reverse((self.rank[exp as usize - self.rank_base], exp)));
            return;
        }
        let a = &ex.arena;
        let i = old as usize;
        // An expanded type, parameter-pattern, or inline-parsed header const-arg expression/statement macro: its
        // output in place, except for a pattern type.
        let mut base = None;
        if (kd == k::TY_MACRO || kd == k::PAT_MACRO || kd == k::E_MACRO || kd == k::STMT_MACRO)
            && let Some(mut roots) = self.exp_roots(old)
        {
            if kd == k::PAT_MACRO || kd == k::E_MACRO || kd == k::STMT_MACRO || !self.is_pattern_type(exp) {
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
        let wi = i - self.want_base;
        if self.want[wi >> 6] >> (wi & 63) & 1 != 0 {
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
            queue.push(Reverse((self.rank[exp as usize - self.rank_base], exp)));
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

struct Shared<'a> {
    ex: &'a Expander,
    rank: &'a [u32],
    rank_base: usize,
    want: &'a [u64],
    want_base: usize,
    dirty: &'a [AtomicU8],
    dirty_base: usize,
    globs: &'a deleg::Globs,
}

/// Walks one file's subtree on the calling worker.
fn emit(c: &Shared<'_>, ld: &Loaded, fi: u32) -> Walked {
    let Shared { ex, rank, rank_base, want, want_base, dirty, dirty_base, globs } = *c;
    let root = ld.file_node[fi as usize];
    let i = root as usize;
    let a = &ex.arena;
    let est = (a.size[i] as usize / 16).clamp(16, 4096);
    let (rows, decls, leaves) = (Vec::with_capacity(est), vec![], vec![]);
    let (n, in_impl_hdr, dead, items, bodies, glob_err) = (0, false, 0, 0, 0, NONE);
    let mut cx = Cx {
        ex,
        rank,
        rank_base,
        want,
        want_base,
        dirty,
        dirty_base,
        rows,
        n,
        in_impl_hdr,
        decls,
        dead,
        items,
        bodies,
        leaves,
        globs,
        glob_err,
    };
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
fn loc_str(ex: &Expander, o: usize) -> String {
    ex.arena
        .tok_lo
        .get(o)
        .and_then(|&t| ex.locate(t as usize))
        .map_or(String::new(), |(p, l, c)| format!(" at {}:{l}:{c}", p.display()))
}

fn collect_crate_files(
    ex: &Expander,
    ld: &Loaded,
    map: &CrateMap,
    lo_crate: usize,
    hi_crate: usize,
    min_node: usize,
) -> Option<Vec<(usize, u32)>> {
    let mut by_crate: Vec<Vec<u32>> = vec![vec![]; hi_crate - lo_crate];
    for (fi, f) in ld.files.iter().enumerate() {
        let c = map.to_ex[f.crate_id as usize];
        let root = ld.file_node[fi];
        if c == NONE
            || (c as usize) < lo_crate
            || (c as usize) >= hi_crate
            || root == NONE
            || !matches!(f.kind, FileKind::Root | FileKind::Module)
        {
            continue;
        }
        if (root as usize) < min_node {
            return None;
        }
        if (f.kind == FileKind::Module && ex.arena.parent[root as usize] == NONE) || ex.dead[root as usize] != 0 {
            continue;
        }
        by_crate[c as usize - lo_crate].push(fi as u32);
    }
    Some(by_crate.iter().enumerate().flat_map(|(rel_c, fs)| fs.iter().map(move |&f| (lo_crate + rel_c, f))).collect())
}

fn build_want_bits(
    ex: &Expander,
    ld: &Loaded,
    order: &[(usize, u32)],
    opaque: &[u32],
    local: &[u32],
    start_node: usize,
    n_old: usize,
) -> Option<Vec<u64>> {
    let mut want = vec![0u64; (n_old - start_node).div_ceil(64)];
    let mut mark = |d: usize| -> bool {
        if d < start_node {
            return false;
        }
        if d < n_old {
            let wd = d - start_node;
            want[wd >> 6] |= 1 << (wd & 63);
        }
        true
    };
    for &d in opaque.iter().chain(local) {
        if !mark(d as usize) {
            return None;
        }
    }
    for &(_, fi) in order {
        if !f_is_root(ld, fi) && !mark(ex.arena.parent[ld.file_node[fi as usize] as usize] as usize) {
            return None;
        }
    }
    Some(want)
}

fn walk_files_par(shared: &Shared<'_>, ld: &Loaded, order: &[(usize, u32)]) -> Vec<Walked> {
    if order.len() <= 2 {
        return order.iter().map(|&(_, fi)| emit(shared, ld, fi)).collect();
    }
    let mut by_size: Vec<usize> = (0..order.len()).collect();
    by_size.sort_unstable_by_key(|&j| Reverse(shared.ex.arena.size[ld.file_node[order[j].1 as usize] as usize]));
    let mut walked: Vec<Option<Walked>> = (0..order.len()).map(|_| None).collect();
    let walked_ptr = Dst(walked.as_mut_ptr());
    shared.ex.pool.for_each_claimed(by_size.len(), 0, |k| {
        let j = by_size[k];
        let w = emit(shared, ld, order[j].1);
        // SAFETY: `by_size` is a permutation of `0..order.len()` and each `k` is claimed once, so slot `j` is unique.
        unsafe { walked_ptr.write(j, Some(w)) };
    });
    walked.into_iter().map(|w| w.expect("every file walked")).collect()
}

fn walk_full_pass1(
    ex: &Expander,
    ld: &Loaded,
    map: &CrateMap,
    n_crates: usize,
    prefault_old: Option<(usize, usize)>,
) -> (Vec<(usize, u32)>, Vec<u32>, Vec<u32>, Vec<Walked>) {
    let n_old = ex.arena.len();
    std::thread::scope(|s| {
        let caps = concorde_cpu::Capabilities::global();
        if let Some((old_addr, touch_len)) = prefault_old {
            s.spawn(move || {
                let step = (concorde_cpu::page_size() / std::mem::size_of::<u32>()).max(1);
                let ptr = old_addr as *mut u32;
                for idx in (0..touch_len).step_by(step) {
                    // SAFETY: `idx < touch_len <= old.capacity()` and nothing reads/writes `old` until Pass 2.
                    unsafe { std::ptr::write_volatile(ptr.add(idx), 0) };
                }
            });
        }
        let inline_ranks = caps.pinned && caps.cpu_threads <= 1;
        let h = (!inline_ranks).then(|| s.spawn(|| ranks(ex)));
        let order = collect_crate_files(ex, ld, map, 0, n_crates, 0).expect("min_node == 0");
        let opaque: Vec<u32> =
            ex.macros.iter().filter(|m| m.opaque && m.def_node != NONE).map(|m| m.def_node).collect();
        let local = local_rules(ex);
        let want = build_want_bits(ex, ld, &order, &opaque, &local, 0, n_old).expect("start_node == 0");
        let (dirty, any_glob) = {
            let _span = concorde_cpu::trace::span("splice: dirty");
            dirty_marks(ex)
        };
        let rank = match h {
            Some(h) => h.join().expect("splice: ranks thread panicked"),
            None => ranks(ex),
        };
        let globs = deleg::Globs::new(ex, any_glob);
        let shared = Shared {
            ex,
            rank: &rank[..],
            rank_base: 0,
            want: &want[..],
            want_base: 0,
            dirty: &dirty[..],
            dirty_base: 0,
            globs: &globs,
        };
        let walked = walk_files_par(&shared, ld, &order);
        // `dirty`, `rank`, `want`, and `globs` drop before Pass 2 to cut peak RSS.
        (order, opaque, local, walked)
    })
}

/// Places one walked file into `dst` at `[b, b + w.n)`, frees its `w.rows`, validates nesting & unsupported syntax,
/// and records its header-path leaves.
///
/// # Safety
/// `[b, b + w.n)` in all 8 `dst` columns and slot `j` of `head_leaves_ptr` must be exclusively owned by the caller.
#[allow(clippy::too_many_arguments)]
unsafe fn place_and_check_file(
    ex: &Expander,
    c: usize,
    w: &mut Walked,
    b: u32,
    dst: &[Dst<u32>; 8],
    cfg_attr: &Mutex<CfgAttrStats>,
    head_cap: &AtomicUsize,
    head_leaves_ptr: Dst<Vec<u32>>,
    j: usize,
    bad: &AtomicUsize,
    unsup: &AtomicUsize,
) {
    let (st, any_pin) = unsafe { place(ex, c, w, b, dst) };
    // `w.rows` is never read after `place`: free each file's `Vec<Row>` in parallel immediately to slash peak RSS.
    drop(std::mem::take(&mut w.rows));
    if st.seen > 0 {
        cfg_attr.lock().unwrap().add(&st);
    }
    let (head, parent, size, flags) = unsafe {
        let at = |col: usize| std::slice::from_raw_parts(dst[col].0.add(b as usize), w.n as usize);
        (at(0), at(1), at(2), at(7))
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
        unsafe { head_leaves_ptr.write(j, hl) };
    }
}

fn check_pass2_errors(ex: &Expander, old: &[u32], bad: usize, unsup: usize) -> Result<(), String> {
    if bad != usize::MAX {
        let o = old[bad] as usize;
        return Err(format!(
            "splice: node {bad} (kind {}) does not nest in its parent{}",
            ex.arena.kind(o),
            loc_str(ex, o)
        ));
    }
    if unsup != usize::MAX {
        let o = old[unsup] as usize;
        let what =
            unsupported(ex.arena.head[o]).unwrap_or("pin ergonomics (`&pin mut T` / `&pin const T` in a signature)");
        return Err(format!("unsupported: {what}{}", loc_str(ex, o)));
    }
    Ok(())
}

fn cols_dst_ptrs(cols: &mut Cols, old: &mut Vec<u32>) -> [Dst<u32>; 8] {
    [
        Dst(cols.head.as_mut_slice().as_mut_ptr()),
        Dst(cols.parent.as_mut_slice().as_mut_ptr()),
        Dst(cols.size.as_mut_slice().as_mut_ptr()),
        Dst(cols.tok_lo.as_mut_slice().as_mut_ptr()),
        Dst(cols.tok_hi.as_mut_slice().as_mut_ptr()),
        Dst(cols.payload.as_mut_slice().as_mut_ptr()),
        Dst(old.as_mut_ptr()),
        Dst(cols.flags.as_mut_slice().as_mut_ptr()),
    ]
}

fn truncate_cols(cols: &mut Cols, n: usize) {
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
}

fn collect_decls_and_leaves(
    walked: &[Walked],
    base: &[u32],
    head_leaves_per_file: Vec<Vec<u32>>,
    body_leaves: &mut Vec<u32>,
    head_leaves: &mut Vec<u32>,
) -> FunnelMap<u32, u32> {
    let total_decls: usize = walked.iter().map(|w| w.decls.len()).sum();
    let total_leaves: usize = walked.iter().map(|w| w.leaves.len()).sum();
    let total_head_leaves: usize = head_leaves_per_file.iter().map(Vec::len).sum();
    let mut decl_new: FunnelMap<u32, u32> = FunnelMap::with_capacity_and_load(total_decls, 0.95);
    body_leaves.reserve(total_leaves);
    head_leaves.reserve(total_head_leaves);
    for ((w, &b), hl) in walked.iter().zip(base).zip(head_leaves_per_file) {
        for &(o, l) in &w.decls {
            decl_new.insert(o, l + b);
        }
        body_leaves.extend(w.leaves.iter().map(|&l| l + b));
        head_leaves.extend(hl);
    }
    decl_new
}

#[allow(clippy::too_many_arguments)]
fn append_crate_ranges(
    ex: &Expander,
    ld: &Loaded,
    lo_crate: usize,
    hi_crate: usize,
    order: &[(usize, u32)],
    base: &[u32],
    walked: &[Walked],
    decl_new: &FunnelMap<u32, u32>,
    start_end: u32,
    total: u32,
    range: &mut Vec<(u32, u32)>,
    root: &mut Vec<u32>,
    files: &mut Vec<(u32, u32)>,
    mod_files: &mut Vec<ModFile>,
    n_dead_dropped: &mut usize,
) {
    let (mut pi, mut end) = (0, start_end);
    for c in lo_crate..hi_crate {
        let lo = end;
        while pi < order.len() && order[pi].0 == c {
            let (fi, b) = (order[pi].1, base[pi]);
            end = if pi + 1 < order.len() { base[pi + 1] } else { total };
            *n_dead_dropped += walked[pi].dead;
            files.push((b, fi));
            if f_is_root(ld, fi) {
                root.push(b);
            } else if let Some(&decl) = decl_new.get(&ex.arena.parent[ld.file_node[fi as usize] as usize]) {
                mod_files.push(ModFile { decl_node: decl, file_node: b });
            }
            pi += 1;
        }
        range.push((lo, end));
    }
}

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
    let mut old = Vec::<u32>::with_capacity(n_old);
    let caps = concorde_cpu::Capabilities::global();
    let prefault_old = (n_old >= (1 << 18) && !concorde_cpu::is_beside() && !(caps.pinned && caps.cpu_threads <= 2))
        .then(|| (old.as_mut_ptr() as usize, if limit.is_some() { n_old * 2 / 3 } else { n_old * 7 / 8 }));
    let (order, opaque, local, mut walked) = walk_full_pass1(ex, ld, map, n_crates, prefault_old);
    if let Some(g) = walked.iter().map(|w| w.glob_err).filter(|&g| g != NONE).min() {
        return Err(format!(
            "unsupported: glob fn delegation whose trait is not found by its name{}",
            loc_str(ex, g as usize)
        ));
    }
    let n_bodies: usize = walked.iter().map(|w| w.bodies).sum();
    let mut base = Vec::with_capacity(order.len());
    let mut total = 0u32;
    for w in &walked {
        base.push(total);
        total += w.n;
    }
    if total as usize > cols.cap() {
        return Err(format!("splice: {total} nodes for columns of {} (subtree sizes overlap)", cols.cap()));
    }
    if old.capacity() < total as usize {
        old.reserve(total as usize);
    }
    let mut by_size: Vec<usize> = (0..order.len()).collect();
    by_size.sort_unstable_by_key(|&j| Reverse(walked[j].n));
    let cfg_attr = Mutex::new(CfgAttrStats::default());
    let head_cap = AtomicUsize::new(0);
    let mut head_leaves_per_file: Vec<Vec<u32>> = vec![Vec::new(); order.len()];
    let head_leaves_ptr = Dst(head_leaves_per_file.as_mut_ptr());
    let (bad, unsup) = (AtomicUsize::new(usize::MAX), AtomicUsize::new(usize::MAX));
    {
        let dst = cols_dst_ptrs(&mut cols, &mut old);
        let walked_ptr = Dst(walked.as_mut_ptr());
        ex.pool.for_each_claimed(by_size.len(), 0, |k| {
            let j = by_size[k];
            // SAFETY: `by_size` is a permutation of `0..order.len()` and ranges `[b, b + w.n)` are disjoint.
            unsafe {
                place_and_check_file(
                    ex, order[j].0, walked_ptr.as_mut(j), base[j], &dst,
                    &cfg_attr, &head_cap, head_leaves_ptr, j, &bad, &unsup,
                );
            }
        });
        // SAFETY: every element below `total` was written (`for_each_claimed` returned).
        unsafe { old.set_len(total as usize) };
    }
    check_pass2_errors(ex, &old, bad.into_inner(), unsup.into_inner())?;
    let (mut body_leaves, mut head_leaves) = (Vec::new(), Vec::new());
    let decl_new = collect_decls_and_leaves(&walked, &base, head_leaves_per_file, &mut body_leaves, &mut head_leaves);
    let n = total as usize;
    truncate_cols(&mut cols, n);
    let opaque_defs: FunnelMap<u32, u32> = opaque.iter().filter_map(|o| decl_new.get(o).map(|&nv| (*o, nv))).collect();
    let local_rules_defs: FunnelMap<u32, u32> =
        local.iter().filter_map(|o| decl_new.get(o).map(|&nv| (*o, nv))).collect();
    let (mut range, mut root) = (Vec::with_capacity(n_crates), Vec::with_capacity(n_crates));
    let (mut files, mut mod_files) = (Vec::with_capacity(order.len()), Vec::with_capacity(order.len()));
    let mut n_dead_dropped = 0usize;
    append_crate_ranges(
        ex, ld, 0, n_crates, &order, &base, &walked, &decl_new, 0, total,
        &mut range, &mut root, &mut files, &mut mod_files, &mut n_dead_dropped,
    );
    let bg_drop = if n_old >= (1 << 18) && !concorde_cpu::is_beside() {
        BgDrop::new(Some(std::thread::spawn(move || {
            concorde_cpu::Qos::Utility.set_current();
            drop(walked);
        })))
    } else {
        drop(walked);
        BgDrop::default()
    };
    Ok((
        Merged {
            n,
            old,
            range,
            root,
            files,
            mod_files,
            n_dead_dropped,
            cfg_attr: cfg_attr.into_inner().unwrap(),
            bodies: n_bodies > 0,
            body_leaves,
            head_leaves,
            head_cap: head_cap.into_inner(),
            opaque_defs,
            local_rules: local,
            local_rules_defs,
            bg_drop,
        },
        cols,
    ))
}

fn f_is_root(ld: &Loaded, fi: u32) -> bool {
    ld.files[fi as usize].kind == FileKind::Root
}

/// Pre-spliced metadata for a [`crate::snapshot::FrontSnapshot`] prefix (`0..prefix_ex_crates`), allowing snapshot
/// consumers to copy the pre-spliced prefix columns verbatim and splice only downstream tail crates.
#[derive(Clone, Debug)]
pub struct SplicedPrefixMeta {
    pub prefix_ex_crates: u32,
    pub prefix_arena_len: u32,
    pub prefix_expansions_len: u32,
    pub prefix_macros_len: u32,
    pub prefix_mod_root_len: u32,
    pub prefix_body_root_len: u32,
    pub n: u32,
    pub n_dead_dropped: usize,
    pub cfg_attr: CfgAttrStats,
    pub bodies: bool,
    pub head_cap: usize,
    pub range: Vec<(u32, u32)>,
    pub root: Vec<u32>,
    pub files: Vec<(u32, u32)>,
    pub mod_files: Vec<ModFile>,
    pub body_leaves: Vec<u32>,
    pub head_leaves: Vec<u32>,
    pub opaque_defs: Vec<(u32, u32)>,
    pub local_rules: Vec<u32>,
    pub local_rules_defs: Vec<(u32, u32)>,
}

/// Owned pre-spliced prefix columns (`head, parent, size, tok_lo, tok_hi, payload, old, flags`) plus metadata,
/// captured on CPU during [`crate::snapshot::FrontSnapshot`] creation (no Metal context required).
pub struct SplicedPrefix {
    pub meta: SplicedPrefixMeta,
    pub cols: [Vec<u32>; 8],
}

/// Zero-copy view of a pre-spliced prefix decoded from a [`crate::snapshot::FrontSnapshot`] payload (8 little-endian
/// `u32` column byte slices backed directly by the snapshot `mmap`).
pub struct SplicedPrefixView<'a> {
    pub meta: SplicedPrefixMeta,
    pub cols: [&'a [u8]; 8],
}

/// Captures the exact pre-spliced columns and metadata of all crates currently in `(ex, ld, map)` on CPU.
pub fn capture_prefix_splice(ex: &Expander, ld: &Loaded, map: &CrateMap) -> Result<SplicedPrefix, String> {
    let _span = concorde_cpu::trace::span("splice: capture_prefix");
    let n_crates = map.to_load.len();
    let n_old = ex.arena.len();
    let (order, opaque, local, mut walked) = walk_full_pass1(ex, ld, map, n_crates, None);
    if let Some(g) = walked.iter().map(|w| w.glob_err).filter(|&g| g != NONE).min() {
        return Err(format!("capture_prefix_splice: unresolved glob fn delegation at node {g}"));
    }
    let n_bodies: usize = walked.iter().map(|w| w.bodies).sum();
    let mut base = Vec::with_capacity(order.len());
    let mut total = 0u32;
    for w in &walked {
        base.push(total);
        total += w.n;
    }
    let n = total as usize;
    let mut cols: [Vec<u32>; 8] = std::array::from_fn(|_| Vec::with_capacity(n));
    let mut by_size: Vec<usize> = (0..order.len()).collect();
    by_size.sort_unstable_by_key(|&j| Reverse(walked[j].n));
    let cfg_attr = Mutex::new(CfgAttrStats::default());
    let head_cap = AtomicUsize::new(0);
    let mut head_leaves_per_file: Vec<Vec<u32>> = vec![Vec::new(); order.len()];
    let head_leaves_ptr = Dst(head_leaves_per_file.as_mut_ptr());
    let (bad, unsup) = (AtomicUsize::new(usize::MAX), AtomicUsize::new(usize::MAX));
    {
        let dst: [Dst<u32>; 8] = std::array::from_fn(|i| Dst(cols[i].as_mut_ptr()));
        let walked_ptr = Dst(walked.as_mut_ptr());
        ex.pool.for_each_claimed(by_size.len(), 0, |k| {
            let j = by_size[k];
            // SAFETY: `by_size` is a permutation of `0..order.len()` and ranges `[b, b + w.n)` are disjoint.
            unsafe {
                place_and_check_file(
                    ex, order[j].0, walked_ptr.as_mut(j), base[j], &dst,
                    &cfg_attr, &head_cap, head_leaves_ptr, j, &bad, &unsup,
                );
            }
        });
        for c in &mut cols {
            // SAFETY: every element in `0..n` was written before `for_each_claimed` returned.
            unsafe { c.set_len(n) };
        }
    }
    if bad.into_inner() != usize::MAX {
        return Err("capture_prefix_splice: non-nesting subtree".into());
    }
    if unsup.into_inner() != usize::MAX {
        return Err("capture_prefix_splice: unsupported syntax in prefix".into());
    }
    let (mut body_leaves, mut head_leaves) = (Vec::new(), Vec::new());
    let decl_new = collect_decls_and_leaves(&walked, &base, head_leaves_per_file, &mut body_leaves, &mut head_leaves);
    let mut opaque_defs: Vec<(u32, u32)> = opaque.iter().filter_map(|o| decl_new.get(o).map(|&nv| (*o, nv))).collect();
    opaque_defs.sort_unstable_by_key(|x| x.0);
    let mut local_rules_defs: Vec<(u32, u32)> =
        local.iter().filter_map(|o| decl_new.get(o).map(|&nv| (*o, nv))).collect();
    local_rules_defs.sort_unstable_by_key(|x| x.0);
    let (mut range, mut root, mut files, mut mod_files) =
        (Vec::with_capacity(n_crates), Vec::with_capacity(n_crates), Vec::with_capacity(order.len()), Vec::new());
    let mut n_dead_dropped = 0usize;
    append_crate_ranges(
        ex, ld, 0, n_crates, &order, &base, &walked, &decl_new, 0, total,
        &mut range, &mut root, &mut files, &mut mod_files, &mut n_dead_dropped,
    );
    Ok(SplicedPrefix {
        meta: SplicedPrefixMeta {
            prefix_ex_crates: n_crates as u32,
            prefix_arena_len: n_old as u32,
            prefix_expansions_len: ex.expansions.len() as u32,
            prefix_macros_len: ex.macros.len() as u32,
            prefix_mod_root_len: ex.mod_root.len() as u32,
            prefix_body_root_len: ex.body_root.len() as u32,
            n: total,
            n_dead_dropped,
            cfg_attr: cfg_attr.into_inner().unwrap(),
            bodies: n_bodies > 0,
            head_cap: head_cap.into_inner(),
            range,
            root,
            files,
            mod_files,
            body_leaves,
            head_leaves,
            opaque_defs,
            local_rules: local,
            local_rules_defs,
        },
        cols,
    })
}

/// Copies `n` little-endian `u32` elements from raw byte slice `src` (`src.len() == n * 4`) into `dst`.
///
/// # Safety
/// `dst..dst + n` must be valid for writes and non-overlapping with `src`.
#[inline]
unsafe fn copy_u32_col_from_bytes(dst: *mut u32, src: &[u8], n: usize) {
    debug_assert_eq!(src.len(), n * 4);
    #[cfg(target_endian = "little")]
    {
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst.cast::<u8>(), n * 4) };
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (i, c) in src.chunks_exact(4).enumerate() {
            unsafe { *dst.add(i) = u32::from_le_bytes(c.try_into().unwrap()) };
        }
    }
}

/// Like [`splice`], reusing pre-spliced prefix columns (`0..prefix.meta.prefix_ex_crates`) via direct parallel memcpy
/// from `prefix` and splicing only downstream tail crates `prefix_ex_crates..n_crates`. Falls back transparently to
/// full [`splice`] if any prefix-disjointness invariant does not hold.
pub fn splice_with_prefix(
    ex: &Expander,
    ld: &Loaded,
    map: &CrateMap,
    mut cols: Cols,
    limit: Option<usize>,
    prefix: &SplicedPrefixView<'_>,
) -> Result<(Merged, Cols), String> {
    let meta = &prefix.meta;
    let n_crates = limit.unwrap_or(map.to_load.len()).min(map.to_load.len());
    let prefix_crates = meta.prefix_ex_crates as usize;
    let start_node = meta.prefix_arena_len as usize;
    let start_exp = meta.prefix_expansions_len as usize;
    let start_macro = meta.prefix_macros_len as usize;
    let prefix_n = meta.n;
    let n_old = ex.arena.len();
    let expected_bytes = (prefix_n as usize).saturating_mul(4);

    // Soundness guards: verify prefix crates/nodes/expansions/macros are strictly disjoint from tail work.
    let sound = n_crates >= prefix_crates
        && n_old >= start_node
        && ex.expansions.len() >= start_exp
        && ex.macros.len() >= start_macro
        && ex.mod_root.len() >= meta.prefix_mod_root_len as usize
        && ex.body_root.len() >= meta.prefix_body_root_len as usize
        && prefix.cols.iter().all(|c| c.len() == expected_bytes)
        && ex.expansions[start_exp..]
            .iter()
            .all(|e| e.node as usize >= start_node && (e.root == NONE || e.root as usize >= start_node))
        && ex.macros[start_macro..].iter().all(|m| m.def_node == NONE || m.def_node as usize >= start_node);
    if !sound {
        return splice(ex, ld, map, cols, limit);
    }

    let Some(order) = collect_crate_files(ex, ld, map, prefix_crates, n_crates, start_node) else {
        return splice(ex, ld, map, cols, limit);
    };
    let tail_opaque: Vec<u32> =
        ex.macros[start_macro..].iter().filter(|m| m.opaque && m.def_node != NONE).map(|m| m.def_node).collect();
    let tail_local = local_rules_from(ex, start_macro);
    let Some(want) = build_want_bits(ex, ld, &order, &tail_opaque, &tail_local, start_node, n_old) else {
        return splice(ex, ld, map, cols, limit);
    };

    let mut walked: Vec<Walked> = if order.is_empty() {
        Vec::new()
    } else {
        let (dirty, any_glob) = dirty_marks_range(ex, start_node, start_exp);
        let rank = ranks_from(ex, start_exp);
        let globs = deleg::Globs::new(ex, any_glob);
        let shared = Shared {
            ex,
            rank: &rank[..],
            rank_base: start_exp,
            want: &want[..],
            want_base: start_node,
            dirty: &dirty[..],
            dirty_base: start_node,
            globs: &globs,
        };
        walk_files_par(&shared, ld, &order)
    };

    if let Some(g) = walked.iter().map(|w| w.glob_err).filter(|&g| g != NONE).min() {
        return Err(format!(
            "unsupported: glob fn delegation whose trait is not found by its name{}",
            loc_str(ex, g as usize)
        ));
    }
    let tail_n_bodies: usize = walked.iter().map(|w| w.bodies).sum();
    let mut base = Vec::with_capacity(order.len());
    let mut total = prefix_n;
    for w in &walked {
        base.push(total);
        total += w.n;
    }
    if total as usize > cols.cap() {
        return Err(format!("splice: {total} nodes for columns of {} (subtree sizes overlap)", cols.cap()));
    }
    let mut old = Vec::<u32>::with_capacity(total as usize);
    let mut by_size: Vec<usize> = (0..order.len()).collect();
    by_size.sort_unstable_by_key(|&j| Reverse(walked[j].n));

    let cfg_attr = Mutex::new(meta.cfg_attr);
    let head_cap = AtomicUsize::new(meta.head_cap);
    let mut head_leaves_per_file: Vec<Vec<u32>> = vec![Vec::new(); order.len()];
    let head_leaves_ptr = Dst(head_leaves_per_file.as_mut_ptr());
    let (bad, unsup) = (AtomicUsize::new(usize::MAX), AtomicUsize::new(usize::MAX));
    {
        const PREFIX_COPY_CHUNK: usize = 1 << 19;
        let dst = cols_dst_ptrs(&mut cols, &mut old);
        let walked_ptr = Dst(walked.as_mut_ptr());
        let prefix_len = prefix_n as usize;
        let chunks_per_col = if prefix_len > 0 { prefix_len.div_ceil(PREFIX_COPY_CHUNK) } else { 0 };
        let n_copy_tasks = chunks_per_col * 8;
        ex.pool.for_each_claimed(n_copy_tasks + by_size.len(), 0, |task_idx| {
            if task_idx < n_copy_tasks {
                let col = task_idx % 8;
                let ci = task_idx / 8;
                let lo = ci * PREFIX_COPY_CHUNK;
                let len = (prefix_len - lo).min(PREFIX_COPY_CHUNK);
                // SAFETY: `(col, lo..lo + len)` is disjoint across all `task_idx < n_copy_tasks`.
                unsafe {
                    copy_u32_col_from_bytes(dst[col].0.add(lo), &prefix.cols[col][lo * 4..(lo + len) * 4], len);
                }
            } else {
                let j = by_size[task_idx - n_copy_tasks];
                // SAFETY: `by_size` is a permutation of `0..order.len()` and ranges `[b, b + w.n)` are disjoint.
                unsafe {
                    place_and_check_file(
                        ex, order[j].0, walked_ptr.as_mut(j), base[j], &dst,
                        &cfg_attr, &head_cap, head_leaves_ptr, j, &bad, &unsup,
                    );
                }
            }
        });
        // SAFETY: `0..prefix_n` and `prefix_n..total` were all written before `for_each_claimed` returned.
        unsafe { old.set_len(total as usize) };
    }
    check_pass2_errors(ex, &old, bad.into_inner(), unsup.into_inner())?;
    let mut body_leaves = meta.body_leaves.clone();
    let mut head_leaves = meta.head_leaves.clone();
    let decl_new = collect_decls_and_leaves(&walked, &base, head_leaves_per_file, &mut body_leaves, &mut head_leaves);
    let n = total as usize;
    truncate_cols(&mut cols, n);

    let mut opaque_defs: FunnelMap<u32, u32> =
        FunnelMap::with_capacity_and_load(meta.opaque_defs.len() + tail_opaque.len(), 0.95);
    opaque_defs.extend(meta.opaque_defs.iter().copied());
    opaque_defs.extend(tail_opaque.iter().filter_map(|o| decl_new.get(o).map(|&nv| (*o, nv))));
    let mut local_rules = Vec::with_capacity(meta.local_rules.len() + tail_local.len());
    local_rules.extend_from_slice(&meta.local_rules);
    local_rules.extend_from_slice(&tail_local);
    let mut local_rules_defs: FunnelMap<u32, u32> =
        FunnelMap::with_capacity_and_load(meta.local_rules_defs.len() + tail_local.len(), 0.95);
    local_rules_defs.extend(meta.local_rules_defs.iter().copied());
    local_rules_defs.extend(tail_local.iter().filter_map(|o| decl_new.get(o).map(|&nv| (*o, nv))));

    let (mut range, mut root) = (Vec::with_capacity(n_crates), Vec::with_capacity(n_crates));
    range.extend_from_slice(&meta.range);
    root.extend_from_slice(&meta.root);
    let (mut files, mut mod_files) =
        (Vec::with_capacity(meta.files.len() + order.len()), Vec::with_capacity(meta.mod_files.len() + order.len()));
    files.extend_from_slice(&meta.files);
    mod_files.extend_from_slice(&meta.mod_files);
    let mut n_dead_dropped = meta.n_dead_dropped;
    append_crate_ranges(
        ex, ld, prefix_crates, n_crates, &order, &base, &walked, &decl_new, prefix_n, total,
        &mut range, &mut root, &mut files, &mut mod_files, &mut n_dead_dropped,
    );
    let bg_drop = if n_old.saturating_sub(start_node) >= (1 << 17) && !concorde_cpu::is_beside() {
        BgDrop::new(Some(std::thread::spawn(move || {
            concorde_cpu::Qos::Utility.set_current();
            drop((walked, decl_new));
        })))
    } else {
        drop((walked, decl_new));
        BgDrop::default()
    };

    Ok((
        Merged {
            n,
            old,
            range,
            root,
            files,
            mod_files,
            n_dead_dropped,
            cfg_attr: cfg_attr.into_inner().unwrap(),
            bodies: meta.bodies || tail_n_bodies > 0,
            body_leaves,
            head_leaves,
            head_cap: head_cap.into_inner(),
            opaque_defs,
            local_rules,
            local_rules_defs,
            bg_drop,
        },
        cols,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave119_small_queue_matches_binary_heap_order() {
        // 1. Empty and single-element inline paths.
        let mut q = Queue::new();
        assert_eq!(q.pop(), None);
        q.push(Reverse((42, 7)));
        assert_eq!(q.pop(), Some(Reverse((42, 7))));
        assert_eq!(q.pop(), None);

        // 2. Promotion to Many + interleaved pushes/pops matches BinaryHeap identically.
        let mut ref_h = BinaryHeap::new();
        let ops: &[Option<(u32, u32)>] = &[
            Some((10, 1)),
            Some((3, 2)),
            None,
            Some((7, 3)),
            Some((1, 4)),
            Some((7, 1)),
            None,
            None,
            Some((2, 9)),
            None,
            None,
            None,
            None,
        ];
        for &op in ops {
            match op {
                Some(v) => {
                    q.push(Reverse(v));
                    ref_h.push(Reverse(v));
                }
                None => {
                    assert_eq!(q.pop(), ref_h.pop());
                }
            }
        }
    }
}
