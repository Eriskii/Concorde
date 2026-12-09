//! Seam 1: `eris-load` output to `eris-expand` input.
//!
//! The expander owns `Vec` copies of the token, source and arena columns (it appends to all of them), so this is a
//! copy of the loader's columns (about 6 ms for the lazy std graph, measured by `front_timing`). Crates that were not
//! loaded (`proc_macro` and its dependency unless asked for) are left out and the crate ids are compacted
//! (`CrateMap`). `mod name;` declarations, in the arena or made by expansion, find their file through the loader's
//! `(parent module, name)` table (`ModResolver`).

use eris_expand::arena::{Arena, NONE, k};
use eris_expand::cfg::CfgSet;
use eris_expand::driver::{CrateInfo, ExpandInput, Expander, FileMeta, ModResolver};
use eris_expand::tok::{Source, Symbols, Toks};
use eris_load::Loaded;
use eris_load::output::FileKind;
use std::collections::HashMap;

/// Compact expander crate id of each loader crate (`NONE` for crates that were not loaded) and back.
pub struct CrateMap {
    pub to_ex: Vec<u32>,
    pub to_load: Vec<u32>,
}

impl CrateMap {
    pub fn new(ld: &Loaded) -> CrateMap {
        let mut to_ex = vec![NONE; ld.crates.len()];
        let mut to_load = vec![];
        for (i, c) in ld.crates.iter().enumerate() {
            if c.root_file != NONE && ld.file_node[c.root_file as usize] != NONE {
                to_ex[i] = to_load.len() as u32;
                to_load.push(i as u32);
            }
        }
        CrateMap { to_ex, to_load }
    }
}

/// The expander for everything `ld` loaded, with its `mod name;` resolver installed (not started).
pub fn expander(ld: &Loaded, map: &CrateMap) -> Expander {
    let toks = Toks::from_slices(ld.kind(), ld.flags(), ld.lo(), ld.hi(), ld.aux());
    let src = Source::new(ld.src().to_vec());
    let syms = Symbols::new(ld.sym_lo().to_vec(), ld.sym_hi().to_vec());
    let arena = Arena {
        head: ld.head().to_vec(),
        parent: ld.parent().to_vec(),
        size: ld.size().to_vec(),
        tok_lo: ld.tok_lo().to_vec(),
        tok_hi: ld.tok_hi().to_vec(),
        payload: ld.payload().to_vec(),
    };
    let crates = map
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
