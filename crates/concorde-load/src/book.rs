//! After a level is placed: file, module and branch tables, diagnostics, and the next level's pending files.

use crate::found::{IncludeKind, Parent, mflag};
use crate::level::Analysis;
use crate::output::*;
use crate::pending::{PendKind, Pending};
use crate::toks::NONE;
use concorde_lex::cpu::CpuLexOutput;

/// Modules waiting for their name symbol: `(module id, batch-local symbol id)`.
pub(crate) type NameFixes = Vec<(u32, u32)>;

impl Loaded {
    pub(crate) fn book(
        &mut self,
        base: usize,
        (tok_base, node_base): (usize, usize),
        lex: &CpuLexOutput,
        parsed: &dyn crate::parser::Parsed,
        an: &Analysis,
    ) -> Result<(Vec<Pending>, NameFixes), String> {
        let n_files = an.found.len();
        let mut next = Vec::new();
        let mut fixes = Vec::new();
        for f in 0..n_files {
            let gf = (base + f) as u32;
            self.file_tok.push(tok_base as u32 + lex.file_token_start[f + 1]);
            let start = if f == 0 { 0 } else { an.file_node_end[f - 1] };
            let root = if an.file_node_end[f] > start { node_base as u32 + start } else { NONE };
            self.file_node.push(root);
            // A file whose inner `#![cfg(..)]` is false is read (rustc has to) but its module does not exist.
            let m = self.files[base + f].module;
            if root != NONE
                && self.files[base + f].kind == FileKind::Module
                && self.cols.mark.head(node_base + parsed.n_nodes())[root as usize] & crate::arena::mark::DEAD != 0
            {
                self.modules[m as usize].flags |= mflag::CFG_FALSE;
            }
            let v = parsed.file_err()[f];
            self.file_err.push(if v == NONE {
                NONE
            } else {
                (v & 0x8000_0000) | ((v & 0x7fff_ffff) + tok_base as u32)
            });
            let found = &an.found[f];
            let mod_base = self.modules.len() as u32;
            let crate_id = self.files[base + f].crate_id;
            for m in &found.mods {
                let id = self.modules.len() as u32;
                let parent = match m.parent {
                    Parent::Module(g) => g,
                    Parent::Local(i) => mod_base + i,
                };
                let inline = m.flags & mflag::INLINE != 0;
                if m.name_local == NONE {
                    self.st.name_fixups.push((id, m.name.clone()));
                } else {
                    fixes.push((id, m.name_local));
                }
                let name = NONE;
                self.modules.push(ModuleRow {
                    crate_id,
                    parent,
                    name,
                    decl_file: gf,
                    decl_node: if m.decl_node == NONE { NONE } else { m.decl_node + node_base as u32 },
                    decl_tok: m.decl_tok + tok_base as u32,
                    body_file: if inline { gf } else { NONE },
                    flags: m.flags | if inline { mflag::LOADED } else { 0 },
                });
                if inline || m.flags & mflag::CFG_FALSE != 0 {
                    continue;
                }
                if m.flags & mflag::LAZY != 0 {
                    self.st.lazy.push(LazyEntry {
                        module: id,
                        crate_id,
                        cands: m.cands.clone(),
                        path: m.path.clone(),
                        done: false,
                    });
                } else {
                    next.push(Pending {
                        crate_id,
                        module: id,
                        kind: PendKind::Module,
                        cands: m.cands.clone(),
                        includer: NONE,
                        path: m.path.clone(),
                    });
                }
            }
            for b in &found.branches {
                let g = |v: u32| if v == NONE { NONE } else { v };
                // A call with no selected branch has the empty range 0..0.
                let (lo, hi) = if b.lo == b.hi { (0, 0) } else { (b.lo + tok_base as u32, b.hi + tok_base as u32) };
                self.branches.push(BranchRow {
                    call_node: if b.call_node == NONE { NONE } else { g(b.call_node) + node_base as u32 },
                    tok_lo: lo,
                    tok_hi: hi,
                });
            }
            self.stats.cfg_errors += found.cfg_errors;
        }
        for e in parsed.errors() {
            self.diags.push(Diag {
                file: (base + e.file) as u32,
                token: e.token + tok_base as u32,
                message: e.message,
            });
        }
        for (f, site) in &an.includes {
            let gf = (base + f) as u32;
            let (kind, doc) = (site.kind, site.doc);
            if doc && !self.st.opts.doc_includes {
                self.stats.doc_includes_skipped += 1;
                continue;
            }
            let row = &self.files[gf as usize];
            let (pk, module) =
                if kind == IncludeKind::Rust { (PendKind::Include, row.module) } else { (PendKind::Data, row.module) };
            next.push(Pending {
                crate_id: row.crate_id,
                module,
                kind: pk,
                cands: vec![(site.path.clone(), None)],
                includer: gf,
                path: Vec::new(),
            });
        }
        Ok((next, fixes))
    }
}
