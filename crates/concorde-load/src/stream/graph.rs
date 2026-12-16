//! The load graph of the streaming loader: files by level, in load order, and the rules that turn what the files
//! declare into the next files to load.
//!
//! Load order is the one of the level-by-level loader: level 0 is the crate roots; a level's files are the module
//! files of the previous level's files (file order, item order), then their `include!` files (token order). A file
//! gets its index and its place in the source buffer when everything before it is known:
//!
//! - **consume** (in order, level after level): once a file has been lexed and walked, its declarations become
//!   module rows and its children slots of the next level. A level is consumed only after the one before it, so
//!   module ids and the order of the children do not depend on timing. When the whole level is consumed, its
//!   includes are appended to the next level, which is then complete ("sealed").
//! - **assign** (in order): a sealed level's files get their index and their place in the source buffer; a file of
//!   level `L + 1` is assigned as soon as the children of the earlier files are consumed, and level `L + 1` is assigned
//!   once level `L` is sealed and assigned, so levels overlap and no worker waits for a whole level.
//!
//! Everything here runs under one lock, a few microseconds per file.

use super::types::{Child, FileFound, Job, Roots};
use crate::found::{IncludeKind, Parent, mflag};
use crate::output::*;
use crate::pending::{PendKind, file_kind};
use crate::toks::NONE;
use std::sync::Arc;

struct Slot {
    child: Option<Child>,
    idx: u32,
    found: Option<Box<FileFound>>,
}

#[derive(Default)]
struct Level {
    slots: Vec<Slot>,
    /// Includes of the files of this level, in order: they follow the module children in the next level.
    incl: Vec<Child>,
    sealed: bool,
    assigned: usize,
    consumed: usize,
    next_sealed: bool,
}

/// Everything the load builds besides the columns.
pub struct Graph {
    levels: Vec<Level>,
    first_active: usize,
    max_files: usize,
    src_cap: usize,
    doc_includes: bool,
    pub next_idx: u32,
    pub src_len: u32,
    pub files: Vec<FileRow>,
    pub file_cx: Vec<Arc<FileState>>,
    /// Files assigned and not handed to the queue yet (the caller does that outside the lock).
    out_jobs: Vec<Job>,
    /// Consumed `FileFound` payloads returned to the caller so heap drops happen outside `Graph`'s mutex.
    garbage: Vec<Box<FileFound>>,
    pub file_start: Vec<u32>,
    pub modules: Vec<ModuleRow>,
    /// Id of the first module row of each file's declarations.
    pub first_module: Vec<u32>,
    /// `(module, name)` of modules a macro declares (no name token).
    pub name_fixups: Vec<(u32, String)>,
    /// `(module, worker, worker-local symbol)` of the others.
    pub mod_names: Vec<(u32, u16, u32)>,
    pub data: Vec<DataFile>,
    data_paths: concorde_cpu::FxSet<std::path::PathBuf>,
    pub root_files: Vec<(u16, u32)>,
    /// Files per level: `(count, bytes)`.
    pub level_sizes: Vec<(usize, usize)>,
    missing: Vec<String>,
    /// Module files not found (`Loaded::missing_mods`).
    pub missing_mods: Vec<(u32, String)>,
    pub error: Option<String>,
    /// Everything is consumed: no more files will appear.
    pub done: bool,
}

impl Graph {
    pub fn new(
        modules: Vec<ModuleRow>,
        roots: Roots,
        max_files: usize,
        src_cap: usize,
        doc_includes: bool,
        est_files: usize,
    ) -> Graph {
        let mut g = Graph {
            levels: Vec::with_capacity(8),
            first_active: 0,
            max_files,
            src_cap,
            doc_includes,
            next_idx: 0,
            src_len: 0,
            files: Vec::with_capacity(est_files),
            file_cx: Vec::with_capacity(est_files),
            out_jobs: Vec::new(),
            garbage: Vec::new(),
            file_start: {
                let mut v = Vec::with_capacity(est_files + 1);
                v.push(0);
                v
            },
            modules,
            first_module: Vec::with_capacity(est_files),
            name_fixups: Vec::new(),
            mod_names: Vec::with_capacity(est_files * 2),
            data: Vec::new(),
            data_paths: Default::default(),
            root_files: Vec::with_capacity(roots.children.len()),
            level_sizes: Vec::with_capacity(8),
            missing: Vec::new(),
            missing_mods: Vec::new(),
            error: None,
            done: false,
        };
        let slots = roots.children.into_iter().map(|c| Slot { child: Some(c), idx: NONE, found: None }).collect();
        g.levels.push(Level { slots, sealed: true, ..Default::default() });
        g
    }

    /// Records what file `idx` (slot `pos` of level `level`) declares and moves the graph forward: assigns and
    /// returns every file that became known, plus consumed `FileFound`s to drop outside the mutex.
    pub fn file_done(&mut self, level: usize, pos: usize, found: FileFound) -> (Vec<Job>, Vec<Box<FileFound>>) {
        self.levels[level].slots[pos].found = Some(Box::new(found));
        self.advance()
    }

    /// Moves the graph forward as far as what is known allows; returns the files that became ready to load and
    /// consumed `FileFound`s to drop outside the mutex.
    pub fn advance(&mut self) -> (Vec<Job>, Vec<Box<FileFound>>) {
        loop {
            while self.first_active < self.levels.len() {
                let lv = &self.levels[self.first_active];
                if lv.sealed && lv.assigned == lv.slots.len() && lv.consumed == lv.slots.len() && lv.next_sealed {
                    self.first_active += 1;
                } else {
                    break;
                }
            }
            let mut progress = false;
            let mut l = self.first_active;
            while l < self.levels.len() {
                progress |= self.assign(l);
                progress |= self.consume(l);
                l += 1;
            }
            if !progress || self.error.is_some() {
                break;
            }
        }
        (std::mem::take(&mut self.out_jobs), std::mem::take(&mut self.garbage))
    }

    /// Where each level stands, for the report of a stuck load: files known, assigned and consumed per level.
    pub fn summary(&self) -> String {
        let levels: Vec<String> = self
            .levels
            .iter()
            .enumerate()
            .map(|(l, lv)| {
                format!(
                    "L{l} {} known/{} assigned/{} consumed{}",
                    lv.slots.len(),
                    lv.assigned,
                    lv.consumed,
                    if lv.sealed { "" } else { " (open)" }
                )
            })
            .collect();
        format!("{} files assigned, done: {}; {}", self.next_idx, self.done, levels.join(", "))
    }

    fn fail(&mut self, msg: String) {
        self.error.get_or_insert(msg);
    }

    fn assign(&mut self, l: usize) -> bool {
        if l > 0 {
            let p = &self.levels[l - 1];
            if !(p.sealed && p.assigned == p.slots.len()) {
                return false;
            }
        }
        let mut progress = false;
        while self.levels[l].assigned < self.levels[l].slots.len() {
            let pos = self.levels[l].assigned;
            let Some(c) = self.levels[l].slots[pos].child.take() else { break };
            if self.next_idx as usize >= self.max_files {
                self.fail(format!("too many files: more than {}", self.max_files));
                return progress;
            }
            let (idx, offset) = (self.next_idx, self.src_len);
            if offset as usize + c.size as usize > self.src_cap {
                self.fail(format!(
                    "source capacity exceeded: {} bytes (LoadOptions::capacity.src_bytes)",
                    offset as usize + c.size as usize
                ));
                return progress;
            }
            self.next_idx += 1;
            self.src_len += c.size;
            self.file_start.push(self.src_len);
            let st = match c.st {
                Some(st) => st,
                // An included file resolves its declarations like the file that includes it.
                None => self.file_cx[c.includer as usize].clone(),
            };
            match c.kind {
                PendKind::Root => self.root_files.push((c.crate_id, idx)),
                PendKind::Module => {
                    let m = &mut self.modules[c.module as usize];
                    m.body_file = idx;
                    m.flags |= mflag::LOADED;
                }
                _ => {}
            }
            self.files.push(FileRow {
                crate_id: c.crate_id,
                kind: file_kind(c.kind),
                module: c.module,
                includer: c.includer,
                level: l as u16,
                path: c.path.clone(),
            });
            self.file_cx.push(st.clone());
            self.first_module.push(NONE);
            self.levels[l].slots[pos].idx = idx;
            self.levels[l].assigned += 1;
            if self.level_sizes.len() <= l {
                self.level_sizes.resize(l + 1, (0, 0));
            }
            self.level_sizes[l].0 += 1;
            self.level_sizes[l].1 += c.size as usize;
            self.out_jobs.push(Job {
                idx,
                level: l as u16,
                pos: pos as u32,
                crate_id: c.crate_id,
                module: c.module,
                path: c.path,
                size: c.size,
                offset,
                priority: 0,
                st,
            });
            progress = true;
        }
        progress
    }

    fn consume(&mut self, l: usize) -> bool {
        if self.done {
            return false;
        }
        if l > 0 {
            let p = &self.levels[l - 1];
            if !(p.sealed && p.consumed == p.slots.len()) {
                return false;
            }
        }
        let mut progress = false;
        loop {
            let lv = &mut self.levels[l];
            let pos = lv.consumed;
            if pos >= lv.slots.len() || lv.slots[pos].found.is_none() {
                break;
            }
            let (mut found, gf) = (lv.slots[pos].found.take().unwrap(), lv.slots[pos].idx);
            lv.consumed += 1;
            self.consume_file(l, gf, &mut found);
            self.garbage.push(found);
            progress = true;
        }
        let lv = &self.levels[l];
        if lv.sealed && lv.consumed == lv.slots.len() && !lv.next_sealed {
            self.seal_next(l);
            progress = true;
        }
        progress
    }

    /// Level `l` is consumed: its includes follow the module children of level `l + 1`, which is complete now.
    fn seal_next(&mut self, l: usize) {
        if !self.missing.is_empty() {
            let m = std::mem::take(&mut self.missing);
            self.fail(format!("{} file(s) not found: {}", m.len(), m.join("; ")));
            return;
        }
        self.levels[l].next_sealed = true;
        let incl = std::mem::take(&mut self.levels[l].incl);
        if self.levels.len() == l + 1 {
            self.levels.push(Level::default());
        }
        let next = &mut self.levels[l + 1];
        next.slots.extend(incl.into_iter().map(|c| Slot { child: Some(c), idx: NONE, found: None }));
        next.sealed = true;
        if next.slots.is_empty() {
            self.done = true;
        }
    }

    /// The module rows and children of one file (the equivalent of `Loaded::book` for one file).
    fn consume_file(&mut self, l: usize, gf: u32, ff: &mut FileFound) {
        let crate_id = self.files[gf as usize].crate_id;
        let file_module = self.files[gf as usize].module;
        if ff.dead && self.files[gf as usize].kind == FileKind::Module {
            self.modules[file_module as usize].flags |= mflag::CFG_FALSE;
        }
        let mod_base = self.modules.len() as u32;
        self.first_module[gf as usize] = mod_base;
        if self.levels.len() == l + 1 {
            self.levels.push(Level::default());
        }
        let worker = ff.worker;
        for (m, kid) in ff.found.mods.iter_mut().zip(ff.kids.iter_mut()) {
            let id = self.modules.len() as u32;
            let parent = match m.parent {
                Parent::Module(g) => g,
                Parent::Local(i) => mod_base + i,
            };
            let inline = m.flags & mflag::INLINE != 0;
            if m.name_local == NONE {
                self.name_fixups.push((id, std::mem::take(&mut m.name)));
            } else {
                self.mod_names.push((id, worker, m.name_local));
            }
            self.modules.push(ModuleRow {
                crate_id,
                parent,
                name: NONE,
                decl_file: gf,
                decl_node: m.decl_node,
                decl_tok: m.decl_tok,
                body_file: if inline { gf } else { NONE },
                flags: m.flags | if inline { mflag::LOADED } else { 0 },
            });
            if inline || m.flags & mflag::CFG_FALSE != 0 {
                continue;
            }
            let Some(mut child) = kid.take() else { continue };
            child.module = id;
            child.includer = NONE;
            if let Some(msg) = child.missing.take() {
                let by = format!(" (declared in {})", self.files[gf as usize].path.display());
                self.missing_mods.push((id, format!("{msg}{by}")));
                continue;
            }
            self.levels[l + 1].slots.push(Slot { child: Some(child), idx: NONE, found: None });
        }
        for inc in ff.includes.iter_mut() {
            if inc.doc && !self.doc_includes {
                continue;
            }
            if let Some(mut c) = inc.file.take() {
                c.includer = gf;
                c.module = file_module;
                c.crate_id = crate_id;
                if let Some(msg) = c.missing.take() {
                    let by = format!(" (included from {})", self.files[gf as usize].path.display());
                    self.missing.push(format!("{msg}{by}"));
                } else {
                    self.levels[l].incl.push(c);
                }
            } else if let Some(d) = inc.data.take() {
                match d {
                    Ok(mut d) => {
                        d.includer = gf;
                        if self.data_paths.insert(d.path.clone()) {
                            self.data.push(d);
                        }
                    }
                    Err(msg) => {
                        let by = format!(" (included from {})", self.files[gf as usize].path.display());
                        self.missing.push(format!("{msg}{by}"));
                    }
                }
            }
        }
        let _ = IncludeKind::Rust;
    }
}
