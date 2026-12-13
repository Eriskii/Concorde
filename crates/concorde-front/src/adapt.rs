//! Seam 1: `concorde-load` output to `concorde-expand` input.
//!
//! The expander owns `Vec`s of the token, source and arena columns (it appends to all of them). The loader's token
//! and arena columns become those `Vec`s without a copy when the process allocator can adopt their mappings
//! (`Loaded::take_columns`, `concorde_cpu::big::adopt`; the binary's allocator can); otherwise, and for the sources,
//! they are copied (about 80 MB, 5 ms of page faults for the std graph). The symbols' text index is built from the
//! loaded source on another thread meanwhile. Crates that were not
//! loaded (`proc_macro` and its dependency unless asked for) are left out and the crate ids are compacted
//! (`CrateMap`). `mod name;` declarations, in the arena or made by expansion, find their file through the loader's
//! `(parent module, name)` table (`ModResolver`).

use crate::upload::{self, Pending};
use concorde_expand::arena::{Arena, NONE, k};
use concorde_expand::cfg::CfgSet;
use concorde_expand::driver::{CrateInfo, ExpandInput, Expander, FileMeta, ModResolver};
use concorde_expand::tok::{Source, Symbols, Toks};
use concorde_load::Loaded;
use concorde_load::output::FileKind;
use std::collections::HashMap;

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

    /// The expander id of the library `i` of `Options::libs` (the loader puts them after the std graph's crates), if
    /// it was loaded.
    pub fn lib(&self, i: usize) -> Option<u16> {
        let c = *self.to_ex.get(concorde_load::graph::STD_GRAPH.len() + i)?;
        (c != NONE).then_some(c as u16)
    }
}

/// A column the expander starts from: handed over by the loader, or a copy being made.
enum Column<T> {
    Taken(Vec<T>),
    Copy(Pending<T>),
}

impl<T> Column<T> {
    fn finish(self) -> Vec<T> {
        match self {
            Column::Taken(v) => v,
            Column::Copy(p) => p.finish(),
        }
    }
}

/// The expander for everything `ld` loaded, with its `mod name;` resolver installed (not started). The token and
/// arena columns move from `ld` into the expander when they can (`Loaded::take_columns`).
pub fn expander(ld: &mut Loaded, map: &CrateMap) -> Expander {
    let (n, na) = (ld.n_tokens, ld.n_nodes);
    let taken = ld.take_columns();
    // The source moves too (25 MB on the std graph); `ld.src()` is gone from here on.
    let taken_src = ld.take_src();
    let ld = &*ld;
    // The columns that did not move (about 80 MB in all), copied by all cores into `Vec`s with room for what expansion
    // appends (about 0.65x the tokens and 0.9x the nodes; a `Vec` that outgrows its allocation moves everything).
    let mut tasks = vec![];
    macro_rules! cp {
        ($taken:expr, $s:expr, $room:expr) => {
            match $taken {
                Some(v) => Column::Taken(v),
                None => Column::Copy(upload::pending($s(ld), $room, &mut tasks)),
            }
        };
    }
    let kind = cp!(taken.kind, Loaded::kind, n * 2);
    let flags = cp!(taken.flags, Loaded::flags, n * 2);
    let lo = cp!(taken.lo, Loaded::lo, n * 2);
    let hi = cp!(taken.hi, Loaded::hi, n * 2);
    let aux = cp!(taken.aux, Loaded::aux, n * 2);
    let src_base = match taken_src {
        Some(v) => Column::Taken(v),
        None => Column::Copy(upload::pending(ld.src(), 0, &mut tasks)),
    };
    let arena_cols = [
        cp!(taken.head, Loaded::head, na * 2),
        cp!(taken.parent, Loaded::parent, na * 2),
        cp!(taken.size, Loaded::size, na * 2),
        cp!(taken.tok_lo, Loaded::tok_lo, na * 2),
        cp!(taken.tok_hi, Loaded::tok_hi, na * 2),
        cp!(taken.payload, Loaded::payload, na * 2),
    ];
    // Zero-filled by the allocator (fresh pages are zero; nothing is touched until used), with the same room.
    let mut ctx = vec![0u32; n];
    ctx.reserve(n);
    // The symbols' text index (about 2 ms, serial) is built from the loaded source meanwhile.
    let mut syms = Symbols::new(ld.sym_lo().to_vec(), ld.sym_hi().to_vec());
    let text = match &src_base {
        Column::Taken(v) => &v[..],
        Column::Copy(_) => ld.src(),
    };
    std::thread::scope(|s| {
        s.spawn(|| syms.prepare_over(text));
        upload::par(tasks);
    });
    let toks =
        Toks { kind: kind.finish(), flags: flags.finish(), lo: lo.finish(), hi: hi.finish(), aux: aux.finish(), ctx };
    let mut src = Source::new(Vec::new());
    src.base = src_base.finish();
    let [head, parent, size, tok_lo, tok_hi, payload] = arena_cols.map(|c| c.finish());
    let mut arena = Arena { head, parent, size, tok_lo, tok_hi, payload };
    let crates = map
        .to_load
        .iter()
        .map(|&c| {
            let row = &ld.crates[c as usize];
            let mut root = ld.file_node[row.root_file as usize];
            if root == NONE {
                // An empty root file (`empty_user_root`): a `FILE` node over no tokens, at the file's place.
                let at = ld.file_tok[row.root_file as usize];
                root = arena.head.len() as u32;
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
            }
            CrateInfo {
                name: row.name.clone(),
                edition: row.edition,
                root,
                cfg: CfgSet::from_lines(row.cfgs.iter().map(String::as_str)),
                env: row.env.clone(),
                deps: row
                    .deps
                    .iter()
                    .filter(|(_, t)| map.to_ex[*t as usize] != NONE)
                    .map(|(n, t)| (n.clone(), map.to_ex[*t as usize] as u16))
                    .collect(),
            }
        })
        .collect();
    let mut ex = Expander::new(ExpandInput { toks, src, syms, arena, crates });
    ex.files =
        ld.files.iter().enumerate().map(|(f, r)| FileMeta { path: r.path.clone(), start: ld.file_start[f] }).collect();
    ex.mod_resolver = Some(ModResolver::new(mod_resolver(ld)));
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
fn mod_resolver(ld: &Loaded) -> impl FnMut(&Expander, u32) -> Option<u32> + Send + 'static + use<> {
    // Root `FILE` node of every module file -> its module.
    let mut file_module: HashMap<u32, u32> = HashMap::new();
    for (fi, f) in ld.files.iter().enumerate() {
        if matches!(f.kind, FileKind::Root | FileKind::Module) && ld.file_node[fi] != NONE {
            file_module.insert(ld.file_node[fi], f.module);
        }
    }
    // (parent module, name) -> module; a cfg-true row wins over a cfg-false one of the same name.
    let mut child: HashMap<(u32, u32), u32> = HashMap::new();
    for (i, m) in ld.modules.iter().enumerate() {
        if m.parent == NONE || m.name == NONE {
            continue;
        }
        let e = child.entry((m.parent, m.name)).or_insert(i as u32);
        if ld.modules[*e as usize].body_file == NONE && m.body_file != NONE {
            *e = i as u32;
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
        let mut inline: Vec<u32> = vec![];
        let mut n = a.parent[node as usize];
        let mut module = None;
        while n != NONE {
            if let Some(&m) = file_module.get(&n) {
                module = Some(m);
                break;
            }
            if a.kind(n as usize) == k::MOD {
                inline.push(a.payload[n as usize]);
            }
            n = a.parent[n as usize];
        }
        let mut m = module?;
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

/// Faults in, on a thread of its own, the pages of the next `toks` tokens and `nodes` nodes of the expander's columns
/// (reserving them first), which round 0 would otherwise fault in on every core at once while it writes its output
/// (first-touch faults on one mapping serialize). Nothing may append to the columns until `Room::join`.
pub fn room(ex: &mut Expander, toks: usize, nodes: usize) -> Room {
    fn spare<T>(v: &mut Vec<T>, extra: usize) -> (usize, usize) {
        v.reserve(extra);
        let len = v.len();
        // SAFETY: inside the allocation (reserved above).
        (unsafe { v.as_mut_ptr().add(len) } as usize, extra * std::mem::size_of::<T>())
    }
    let t = &mut ex.toks;
    let a = &mut ex.arena;
    let regions = [
        spare(&mut t.kind, toks),
        spare(&mut t.flags, toks),
        spare(&mut t.lo, toks),
        spare(&mut t.hi, toks),
        spare(&mut t.aux, toks),
        spare(&mut t.ctx, toks),
        spare(&mut a.head, nodes),
        spare(&mut a.parent, nodes),
        spare(&mut a.size, nodes),
        spare(&mut a.tok_lo, nodes),
        spare(&mut a.tok_hi, nodes),
        spare(&mut a.payload, nodes),
    ];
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
