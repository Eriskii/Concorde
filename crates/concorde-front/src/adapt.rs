//! Seam 1: `concorde-load` output to `concorde-expand` input.
//!
//! Copies the loader's token, source, and arena columns in parallel into the expander's growable `Vec`s, builds the
//! symbol text index concurrently, compacts crate ids (`CrateMap`), and wires the `mod name;` file resolver.

use crate::upload;
use concorde_expand::arena::{Arena, NONE, k};
use concorde_expand::cfg::CfgSet;
use concorde_expand::driver::{CrateInfo, ExpandInput, Expander, FileMeta, ModResolver};
use concorde_expand::tok::{Source, Symbols, Toks};
use concorde_load::Loaded;
use concorde_load::elastic_hash::FunnelMap;
use concorde_load::output::FileKind;

/// Compact expander crate id of each loader crate (`NONE` for crates that were not loaded) and back.
pub struct CrateMap {
    pub to_ex: Vec<u32>,
    pub to_load: Vec<u32>,
}

/// Whether the user crate `c`'s root file has no tokens: the loader made it no `FILE` node (a file's node covers its
/// tokens), and `expander` gives it one, so the crate exists (rustc's `--test` harness runs its zero tests:
/// tests/ui `test-attrs/issue-16597-empty.rs`).
fn empty_user_root(ld: &Loaded, c: &concorde_load::output::CrateRow) -> bool {
    let f = c.root_file as usize;
    c.user && c.root_file != NONE && ld.file_node[f] == NONE && ld.file_tok.get(f) == ld.file_tok.get(f + 1)
}

impl CrateMap {
    pub fn new(ld: &Loaded) -> CrateMap {
        let mut to_ex = vec![NONE; ld.crates.len()];
        let mut to_load = vec![];
        for (i, c) in ld.crates.iter().enumerate() {
            if c.root_file != NONE && ld.file_node[c.root_file as usize] != NONE || empty_user_root(ld, c) {
                to_ex[i] = to_load.len() as u32;
                to_load.push(i as u32);
            }
        }
        CrateMap { to_ex, to_load }
    }

    /// User crate rows list implicit sysroot fallbacks before explicit `--extern` deps; drop any sysroot fallback
    /// shadowed by an explicit dep of the same name so expansion and resolution agree on the target crate.
    pub(crate) fn deps(&self, row: &concorde_load::output::CrateRow) -> Vec<(String, u16)> {
        let implicit = if row.user {
            row.deps.partition_point(|&(_, id)| (id as usize) < concorde_load::graph::STD_GRAPH.len())
        } else {
            0
        };
        let explicit = &row.deps[implicit..];
        let mut deps = Vec::with_capacity(row.deps.len());
        for (i, (name, id)) in row.deps.iter().enumerate() {
            let Some(&target) = self.to_ex.get(*id as usize) else { continue };
            if target == NONE || (i < implicit && explicit.iter().any(|(other, _)| other == name)) {
                continue;
            }
            deps.push((name.clone(), target as u16));
        }
        deps
    }

    /// The expander id of the library `i` of `Options::libs` (the loader puts them after the std graph's crates), if
    /// it was loaded.
    pub fn lib(&self, i: usize) -> Option<u16> {
        let c = *self.to_ex.get(concorde_load::graph::STD_GRAPH.len() + i)?;
        (c != NONE).then_some(c as u16)
    }

    /// The expander id of the first crate after std's and the first `libs` libraries (the number of crates, if there is
    /// none).
    pub fn first_after(&self, libs: usize) -> u16 {
        let at = (concorde_load::graph::STD_GRAPH.len() + libs) as u32;
        self.to_load.iter().position(|&c| c >= at).unwrap_or(self.to_load.len()) as u16
    }
}

/// The expander for everything `ld` loaded, with its `mod name;` resolver installed (not started).
pub fn expander(ld: &Loaded, map: &CrateMap) -> Expander {
    expander_with_cap(ld, map, ld.n_tokens * 2, ld.n_nodes * 2)
}

/// Like [`expander`], reserving virtual capacity for `tok_cap` tokens and `node_cap` arena nodes up front so body
/// staging and parsing never trigger multi-hundred-megabyte serial `Vec` reallocations.
pub fn expander_with_cap(ld: &Loaded, map: &CrateMap, tok_cap: usize, node_cap: usize) -> Expander {
    expander_with_cap_on_pool(ld, map, tok_cap, node_cap, concorde_cpu::shared_pool())
}

/// Like [`expander_with_cap`], running its parallel column copies and symbol-table indexing on `pool` instead of
/// `shared_pool()` (used by `beside = true` front runs so a concurrent proc-macro host build never stalls on
/// `shared_pool().job_lock`).
pub fn expander_with_cap_on_pool(
    ld: &Loaded,
    map: &CrateMap,
    tok_cap: usize,
    node_cap: usize,
    pool: &concorde_cpu::Pool,
) -> Expander {
    let (n, na) = (ld.n_tokens, ld.n_nodes);
    let tok_cap = tok_cap.max(n);
    let node_cap = node_cap.max(na);
    let (kind, t_kind) = upload::pending_col(ld.kind(), tok_cap);
    let (flags, t_flags) = upload::pending_col(ld.flags(), tok_cap);
    let (lo, t_lo) = upload::pending_col(ld.lo(), tok_cap);
    let (hi, t_hi) = upload::pending_col(ld.hi(), tok_cap);
    let (aux, t_aux) = upload::pending_col(ld.aux(), tok_cap);
    let (src_base, t_src) = upload::pending_col(ld.src(), 0);
    let (head, t_head) = upload::pending_col(ld.head(), node_cap);
    let (parent, t_parent) = upload::pending_col(ld.parent(), node_cap);
    let (size, t_size) = upload::pending_col(ld.size(), node_cap);
    let (tok_lo, t_tok_lo) = upload::pending_col(ld.tok_lo(), node_cap);
    let (tok_hi, t_tok_hi) = upload::pending_col(ld.tok_hi(), node_cap);
    let (payload, t_payload) = upload::pending_col(ld.payload(), node_cap);
    // Demand-zero `calloc` (`vec![0u32; tok_cap]`, truncated to `n`): loaded tokens start in context 0, so reading
    // them hits the shared OS zero page with zero `write_bytes` traffic or physical page faults during `adapt`.
    let mut ctx = vec![0u32; tok_cap];
    ctx.truncate(n);
    let tasks = upload::interleave(vec![
        (ld.src().len(), t_src),
        (n * 4, t_lo),
        (n * 4, t_hi),
        (n * 4, t_aux),
        (na * 4, t_head),
        (na * 4, t_parent),
        (na * 4, t_size),
        (na * 4, t_tok_lo),
        (na * 4, t_tok_hi),
        (na * 4, t_payload),
        (n, t_kind),
        (n, t_flags),
    ]);
    let mut sym_lo = Vec::new();
    let mut sym_hi = Vec::new();
    let text = ld.src();
    let mut crates = Vec::new();
    let mut files = Vec::new();
    let mut resolver = None;
    // Run crate/file metadata, symbol offset copies, and mod-resolver construction on `pool` alongside the column
    // copies (zero OS thread spawns), then build the symbol text index in parallel across all cores (`prepare_over_par`)
    // so 400K-symbol graphs never tail-straggle on one thread.
    let mut all_tasks: Vec<upload::Task<'_>> = Vec::with_capacity(tasks.len() + 3);
    all_tasks.push(Box::new(|| {
        sym_lo = ld.sym_lo().to_vec();
        sym_hi = ld.sym_hi().to_vec();
    }));
    all_tasks.push(Box::new(|| {
        crates = map
            .to_load
            .iter()
            .map(|&c| {
                let row = &ld.crates[c as usize];
                CrateInfo {
                    name: row.name.clone(),
                    edition: row.edition,
                    root: ld.file_node[row.root_file as usize],
                    cfg: CfgSet::from_lines(row.cfgs.iter().map(String::as_str)),
                    env: row.env.clone(),
                    deps: map.deps(row),
                }
            })
            .collect();
        files = ld
            .files
            .iter()
            .enumerate()
            .map(|(f, r)| FileMeta { path: r.path.clone(), start: ld.file_start[f] })
            .collect();
    }));
    all_tasks.push(Box::new(|| {
        resolver = Some(ModResolver::new(mod_resolver(ld)));
    }));
    all_tasks.extend(tasks);
    upload::par_on(pool, all_tasks);
    let mut syms = Symbols::new(sym_lo, sym_hi);
    syms.prepare_over_par(text, pool);
    let resolver = resolver.expect("adapt mod resolver");
    let toks = Toks {
        kind: kind.finish(),
        flags: flags.finish(),
        lo: lo.finish().into(),
        hi: hi.finish().into(),
        aux: aux.finish(),
        ctx,
    };
    let mut src = Source::new(Vec::new());
    src.base = src_base.finish().into();
    let mut arena = Arena {
        head: head.finish(),
        parent: parent.finish(),
        size: size.finish(),
        tok_lo: tok_lo.finish(),
        tok_hi: tok_hi.finish(),
        payload: payload.finish(),
    };
    for (ci, &c) in map.to_load.iter().enumerate() {
        if crates[ci].root == NONE {
            // An empty root file (`empty_user_root`): a `FILE` node over no tokens, at the file's place.
            let at = ld.file_tok[ld.crates[c as usize].root_file as usize];
            let root = arena.head.len() as u32;
            for (col, v) in [
                (&mut arena.head, k::FILE as u32),
                (&mut arena.parent, NONE),
                (&mut arena.size, 1),
                (&mut arena.tok_lo, at),
                (&mut arena.tok_hi, at),
                (&mut arena.payload, 0),
            ] {
                col.push(v);
            }
            crates[ci].root = root;
        }
    }
    let mut ex = Expander::new(ExpandInput { toks, src, syms, arena, crates });
    ex.opts.target_x86_64 = ld.target().arch == concorde_load::Arch::X86_64;
    ex.files = files;
    ex.mod_resolver = Some(resolver);
    ex
}

/// Gives the empty root files the `FILE` nodes `expander` made for them (`empty_user_root`), as the loader's own.
pub fn link_empty_roots(ld: &mut Loaded, map: &CrateMap, ex: &Expander) {
    for (e, &c) in map.to_load.iter().enumerate() {
        let f = ld.crates[c as usize].root_file as usize;
        if ld.file_node[f] == NONE {
            ld.file_node[f] = ex.crates[e].root;
        }
    }
}

/// `mod name;` node -> root `FILE` node of the loaded file, by the module the declaration sits in.
pub(crate) fn mod_resolver(ld: &Loaded) -> impl FnMut(&Expander, u32) -> Option<u32> + Send + 'static + use<> {
    // Root `FILE` node of every module file -> its module (frozen 95%-dense FunnelMap, R-4).
    let n_mod_files = ld
        .files
        .iter()
        .enumerate()
        .filter(|&(fi, f)| matches!(f.kind, FileKind::Root | FileKind::Module) && ld.file_node[fi] != NONE)
        .count();
    let mut file_module: FunnelMap<u32, u32> = FunnelMap::with_capacity_and_load(n_mod_files, 0.95);
    for (fi, f) in ld.files.iter().enumerate() {
        if matches!(f.kind, FileKind::Root | FileKind::Module) && ld.file_node[fi] != NONE {
            file_module.insert(ld.file_node[fi], f.module);
        }
    }
    // (parent module, name) -> module; skip cfg-false rows, and a loaded file wins over an unloaded one.
    let n_live_mods = ld
        .modules
        .iter()
        .filter(|m| m.parent != NONE && m.name != NONE && m.flags & concorde_load::found::mflag::CFG_FALSE == 0)
        .count();
    let mut child: FunnelMap<(u32, u32), u32> = FunnelMap::with_capacity_and_load(n_live_mods, 0.95);
    for (i, m) in ld.modules.iter().enumerate() {
        if m.parent == NONE || m.name == NONE || m.flags & concorde_load::found::mflag::CFG_FALSE != 0 {
            continue;
        }
        let key = (m.parent, m.name);
        if let Some(prev) = child.get_mut(&key) {
            if ld.modules[*prev as usize].body_file == NONE && m.body_file != NONE {
                *prev = i as u32;
            }
        } else {
            child.insert_unique(key, i as u32);
        }
    }
    let body: Vec<(u32, bool)> = ld
        .modules
        .iter()
        .map(|m| (m.body_file, m.body_file != NONE && ld.files[m.body_file as usize].kind == FileKind::Module))
        .collect();
    let file_node = ld.file_node.clone();
    move |ex: &Expander, node: u32| {
        let a = &ex.arena;
        let mut stack = [0u32; 8];
        let mut slen = 0usize;
        let mut heap: Option<Vec<u32>> = None;
        let mut n = a.parent[node as usize];
        let mut module = None;
        while n != NONE {
            if let Some(&m) = file_module.get(&n) {
                module = Some(m);
                break;
            }
            if a.kind(n as usize) == k::MOD {
                let name = a.payload[n as usize];
                if let Some(v) = heap.as_mut() {
                    v.push(name);
                } else if slen < stack.len() {
                    stack[slen] = name;
                    slen += 1;
                } else {
                    let mut v = Vec::with_capacity(16);
                    v.extend_from_slice(&stack);
                    v.push(name);
                    heap = Some(v);
                }
            }
            n = a.parent[n as usize];
        }
        let mut m = module?;
        let inline: &[u32] = match heap.as_deref() {
            Some(v) => v,
            None => &stack[..slen],
        };
        for &name in inline.iter().rev() {
            m = *child.get(&(m, name))?;
        }
        let target = *child.get(&(m, a.payload[node as usize]))?;
        let (bf, is_file) = body[target as usize];
        (is_file && file_node[bf as usize] != NONE).then(|| file_node[bf as usize])
    }
}

/// Pages of the room after the expander's token and arena columns, faulted in on a thread of its own (`room`).
pub struct Room(Option<std::thread::JoinHandle<()>>);

impl Room {
    /// Waits until the pages are in; call it before the expander appends anything.
    pub fn join(mut self) {
        if let Some(h) = self.0.take() {
            h.join().expect("prefault thread panicked");
        }
    }
}

impl Drop for Room {
    fn drop(&mut self) {
        if let Some(h) = self.0.take() {
            let _ = h.join();
        }
    }
}

/// Maximum total bytes prefaulted speculatively by [`room`] across all 12 expander columns on RSS-constrained builds
/// (`64 MiB`): keeps small/medium crates and lazy-majority workspaces (`makima`) lean while preventing speculative
/// zero-page dirtying before expansion even runs.
pub(crate) const ROOM_PREFAULT_TIGHT_BYTES: usize = 64 << 20;

/// Maximum total bytes prefaulted speculatively by [`room`] on `> 16 GiB` hosts without tight RSS constraints
/// (`512 MiB`): eliminates round-0 XNU `vm_map` zero-page contention on eager-majority workspaces like `rustc-main`,
/// while `Expander::madvise_free_spare()` still reclaims any unused tail before `splice`.
pub(crate) const ROOM_PREFAULT_WIDE_BYTES: usize = 512 << 20;

/// Faults in, on a thread of its own, the pages of the next `toks` tokens and `nodes` nodes of the expander's columns
/// (reserving them first), which round 0 would otherwise fault in on every core at once while it writes its output
/// (first-touch faults on one mapping serialize). Nothing may append to the columns until `Room::join`.
pub fn room(ex: &mut Expander, toks: usize, nodes: usize) -> Room {
    let cap = if crate::run::tight_rss_budget() { ROOM_PREFAULT_TIGHT_BYTES } else { ROOM_PREFAULT_WIDE_BYTES };
    room_with_cap(ex, toks, nodes, cap)
}

/// Like [`room`], capping speculative reserve/prefault across all 12 expander columns to `max_bytes`.
pub(crate) fn room_with_cap(ex: &mut Expander, toks: usize, nodes: usize, max_bytes: usize) -> Room {
    fn spare<T>(v: &mut Vec<T>, extra: usize) -> (usize, usize) {
        v.reserve(extra);
        let len = v.len();
        // SAFETY: inside the allocation (reserved above).
        (unsafe { v.as_mut_ptr().add(len) } as usize, extra * std::mem::size_of::<T>())
    }
    let t = &mut ex.toks;
    let a = &mut ex.arena;
    let raw_bytes = toks.saturating_mul(18).saturating_add(nodes.saturating_mul(24));
    let (toks_pf, nodes_pf) = if raw_bytes > max_bytes && raw_bytes > 0 {
        (
            ((toks as u128 * max_bytes as u128) / raw_bytes as u128) as usize,
            ((nodes as u128 * max_bytes as u128) / raw_bytes as u128) as usize,
        )
    } else {
        (toks, nodes)
    };
    let regions = [
        spare(&mut t.kind, toks_pf),
        spare(&mut t.flags, toks_pf),
        spare(t.lo.tail_mut(), toks_pf),
        spare(t.hi.tail_mut(), toks_pf),
        spare(&mut t.aux, toks_pf),
        spare(&mut t.ctx, toks_pf),
        spare(&mut a.head, nodes_pf),
        spare(&mut a.parent, nodes_pf),
        spare(&mut a.size, nodes_pf),
        spare(&mut a.tok_lo, nodes_pf),
        spare(&mut a.tok_hi, nodes_pf),
        spare(&mut a.payload, nodes_pf),
    ];
    if toks_pf == 0 && nodes_pf == 0 {
        return Room(None);
    }
    let caps = concorde_cpu::Capabilities::global();
    // On pinned <= 2-thread concurrent builds (e.g. parallel Cargo `build.rs`) or while running `beside` a
    // critical-path proc-macro host build, reserve capacity without spawning extra normal-QoS page-fault threads
    // that oversubscribe P-cores, bloat simultaneous RSS, and contend on XNU's `vm_map` lock.
    if (caps.pinned && caps.cpu_threads <= 2) || concorde_cpu::is_beside() {
        return Room(None);
    }
    Room(Some(std::thread::spawn(move || {
        let page = concorde_cpu::page_size();
        for (addr, bytes) in regions {
            // The first byte of each page from the first page boundary on (the page holding the last elements is in
            // already).
            let mut p = addr.next_multiple_of(page);
            while p < addr + bytes {
                // SAFETY: spare capacity of a column nobody writes until `Room::join` (the caller's contract); any
                // value may stand in spare capacity.
                unsafe { std::ptr::write_volatile(p as *mut u8, 0) };
                p += page;
            }
        }
    })))
}
