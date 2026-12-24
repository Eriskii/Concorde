//! Host-side dump of the T1 tables in the oracle's `sigs` format (`crates/concorde-oracle/FORMAT.md`), regions erased.
//! A development tool: it decodes buffers after the GPU finished, nothing here is on the critical path.

mod compare;
mod fields;
mod paths;
pub mod pattern;
mod records;
pub mod repr;
mod support;

pub use compare::{Agreement, compare, erase_regions, parse_records};
pub use paths::DefPaths;
pub use records::Rec;
pub use support::OracleItems;

use crate::print::{Names, Printer};
use crate::solve_cpu::tcx::FxMap;
use crate::tables::Lowered;
use concorde_resolve::Resolved;
use concorde_resolve::consts::{NONE, dk};
use concorde_resolve::harness::Corpus;
use concorde_resolve::output::Def;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// Everything the record builders read.
pub struct Dump<'a> {
    pub c: &'a Corpus,
    pub r: &'a Resolved,
    pub l: &'a Lowered,
    pub defs: Vec<Def>,
    /// Def path of defs that the oracle's numbering names (impls, foreign mods): joined by span.
    pub path_override: HashMap<u32, String>,
    paths: Mutex<HashMap<u32, String>>,
    /// Node -> def, built on first use (`def_of`, for the record dumps).
    def_of_node: OnceLock<FxMap<u32, u32>>,
    /// Per impl, foreign mod and field: its ordinal among the earlier defs of its parent with the same kind (the
    /// path segments `{impl#N}`, `{extern#N}` and tuple field indices); 0 for other defs.
    ordinals: Vec<u32>,
    /// With oracle numbering known (`path_override` filled), impls it does not list get a key no record can match.
    pub strict_join: bool,
}

/// Computes per-def ordinals for the only def kinds whose path segment uses an ordinal (`IMPL`, `FOREIGN_MOD`, and
/// unnamed tuple `FIELD`s where `name == NONE`), skipping all named fields (~95% of `FIELD`s) and coalescing
/// contiguous `(parent, kind)` runs in registers before updating `counts`.
fn compute_ordinals(defs: &[Def]) -> Vec<u32> {
    let mut counts: FxMap<(u32, u32), u32> = FxMap::with_capacity_and_hasher(defs.len() / 32, Default::default());
    let mut ordinals = Vec::with_capacity(defs.len());
    let mut last_key: Option<(u32, u32)> = None;
    let mut last_next = 0u32;
    for d in defs {
        if !(d.kind == dk::IMPL || d.kind == dk::FOREIGN_MOD || (d.kind == dk::FIELD && d.name == NONE)) {
            ordinals.push(0);
            continue;
        }
        let key = (d.parent, d.kind);
        if last_key == Some(key) {
            ordinals.push(last_next);
            last_next += 1;
        } else {
            if let Some(prev) = last_key {
                counts.insert(prev, last_next);
            }
            let cur = counts.get(&key).copied().unwrap_or(0);
            ordinals.push(cur);
            last_key = Some(key);
            last_next = cur + 1;
        }
    }
    ordinals
}

impl<'a> Dump<'a> {
    pub fn new(c: &'a Corpus, r: &'a Resolved, l: &'a Lowered, path_override: HashMap<u32, String>) -> Self {
        let defs = r.defs();
        let ordinals = compute_ordinals(&defs);
        Dump {
            c,
            r,
            l,
            defs,
            path_override,
            paths: Mutex::default(),
            def_of_node: OnceLock::new(),
            ordinals,
            strict_join: false,
        }
    }

    pub fn printer(&self) -> Printer<'_> {
        Printer::new(self.l.interner.view(), self)
    }

    pub fn head(&self, n: u32) -> u32 {
        self.c.parsed.ast.head.as_slice()[n as usize]
    }

    pub fn kind(&self, n: u32) -> u16 {
        concorde_syntax::ast::kind_of(self.head(n))
    }

    pub fn flags(&self, n: u32) -> u32 {
        concorde_syntax::ast::flags_of(self.head(n))
    }

    pub fn payload(&self, n: u32) -> u32 {
        self.c.parsed.ast.payload.as_slice()[n as usize]
    }

    pub fn size(&self, n: u32) -> u32 {
        self.c.parsed.ast.size.as_slice()[n as usize]
    }

    pub fn children(&self, n: u32) -> Vec<u32> {
        self.c.parsed.children(n as usize).into_iter().map(|c| c as u32).collect()
    }

    pub fn def_of(&self, node: u32) -> Option<u32> {
        let m = self.def_of_node.get_or_init(|| {
            let mut m = FxMap::with_capacity_and_hasher(self.defs.len(), Default::default());
            m.extend(self.defs.iter().map(|d| (d.node, d.id)));
            m
        });
        m.get(&node).copied()
    }

    /// W node of an arena node, if it has one.
    pub fn w_of(&self, node: u32) -> Option<usize> {
        let w = self.l.wpos.as_slice()[node as usize];
        (w != NONE).then_some(w as usize)
    }

    /// Lowering result of arena node `node` (a type, tagged const or list), if computed.
    pub fn out_of(&self, node: u32) -> Option<u32> {
        let w = self.w_of(node)?;
        let o = self.l.out.as_slice()[w];
        (o != NONE).then_some(o)
    }

    pub fn sym(&self, s: u32) -> String {
        self.c.sym_text(s)
    }

    /// The def path in the oracle's spelling: named segments, `{impl#N}` / `{extern#N}` from the span join (or by
    /// our own count when there is none).
    pub fn path(&self, d: u32) -> String {
        if let Some(p) = self.paths.lock().unwrap().get(&d) {
            return p.clone();
        }
        let Some(&def) = self.defs.get(d as usize) else {
            return format!("{{def#{d}}}");
        };
        let p = if let Some(o) = self.path_override.get(&d) {
            o.clone()
        } else {
            let label = match def.kind {
                dk::IMPL | dk::FOREIGN_MOD if self.strict_join => format!("{{unjoined#{d}}}"),
                dk::IMPL => format!("{{impl#{}}}", self.ordinal(d)),
                dk::FOREIGN_MOD => format!("{{extern#{}}}", self.ordinal(d)),
                dk::FIELD if def.name == NONE => self.ordinal(d).to_string(),
                _ => self.sym(def.name),
            };
            if def.parent == NONE { label } else { format!("{}::{}", self.path(def.parent), label) }
        };
        self.paths.lock().unwrap().insert(d, p.clone());
        p
    }

    /// Ordinal of an impl, foreign mod or field among its parent's children of that kind, in def order (a tuple
    /// field's index).
    fn ordinal(&self, d: u32) -> usize {
        self.ordinals.get(d as usize).copied().unwrap_or(0) as usize
    }
}

impl Names for Dump<'_> {
    fn sym(&self, sym: u32) -> String {
        self.c.sym_text(sym)
    }

    fn def_path(&self, def: u32) -> String {
        self.path(def)
    }

    fn def_name(&self, def: u32) -> String {
        self.defs.get(def as usize).map_or_else(|| format!("{{def#{def}}}"), |d| self.sym(d.name))
    }

    fn parent_def(&self, def: u32) -> u32 {
        self.defs.get(def as usize).map_or(NONE, |d| d.parent)
    }

    fn generics_count(&self, def: u32) -> usize {
        let Some(d) = self.defs.get(def as usize) else {
            return 0;
        };
        let ginfo = self.l.ginfo.as_slice();
        ginfo.get(d.node as usize).map_or(0, |g| g[2] as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_def(id: u32, kind: u32, parent: u32, name: u32) -> Def {
        Def { id, node: 0, kind, attrs: 0, name, parent, module: 0, cidx: NONE, krate: 0, vis: 0 }
    }

    #[test]
    fn compute_ordinals_skips_named_fields_and_preserves_interleaved_counts() {
        let defs = vec![
            mk_def(0, dk::MOD, NONE, 1),
            mk_def(1, dk::IMPL, 0, NONE),         // impl #0 in mod 0
            mk_def(2, dk::IMPL, 0, NONE),         // impl #1 in mod 0 (contiguous)
            mk_def(3, dk::FOREIGN_MOD, 0, NONE),  // extern #0 in mod 0
            mk_def(4, dk::IMPL, 0, NONE),         // impl #2 in mod 0 (interleaved!)
            mk_def(5, dk::STRUCT, 0, 2),
            mk_def(6, dk::FIELD, 5, 10),          // named field -> 0 (skipped)
            mk_def(7, dk::FIELD, 5, 11),          // named field -> 0 (skipped)
            mk_def(8, dk::STRUCT, 0, 3),
            mk_def(9, dk::FIELD, 8, NONE),        // tuple field #0
            mk_def(10, dk::FIELD, 8, NONE),       // tuple field #1
            mk_def(11, dk::FIELD, 8, NONE),       // tuple field #2
            mk_def(12, dk::FOREIGN_MOD, 0, NONE), // extern #1 in mod 0 (interleaved!)
        ];
        assert_eq!(compute_ordinals(&defs), vec![0, 0, 1, 0, 2, 0, 0, 0, 0, 0, 1, 2, 1]);
    }
}
