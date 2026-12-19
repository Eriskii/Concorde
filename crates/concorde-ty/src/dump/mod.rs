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

impl<'a> Dump<'a> {
    pub fn new(c: &'a Corpus, r: &'a Resolved, l: &'a Lowered, path_override: HashMap<u32, String>) -> Self {
        let defs = r.defs();
        // Only the kinds whose path segment is an ordinal are counted.
        let mut counts: FxMap<(u32, u32), u32> = FxMap::with_capacity_and_hasher(defs.len() / 8, Default::default());
        let ordinals = defs
            .iter()
            .map(|d| {
                if !matches!(d.kind, dk::IMPL | dk::FOREIGN_MOD | dk::FIELD) {
                    return 0;
                }
                let n = counts.entry((d.parent, d.kind)).or_insert(0);
                *n += 1;
                *n - 1
            })
            .collect();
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
