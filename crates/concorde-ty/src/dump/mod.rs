//! Host-side dump of the T1 tables in the oracle's `sigs` format (`crates/concorde-oracle/FORMAT.md`), regions erased.
//! A development tool: it decodes buffers after the GPU finished, nothing here is on the critical path.

mod compare;
mod fields;
mod records;
mod support;

pub use compare::{Agreement, compare, erase_regions, parse_records};
pub use records::Rec;
pub use support::OracleItems;

use crate::print::{Names, Printer};
use crate::tables::Lowered;
use concorde_resolve::Resolved;
use concorde_resolve::consts::{NONE, dk};
use concorde_resolve::harness::Corpus;
use concorde_resolve::output::Def;
use std::cell::RefCell;
use std::collections::HashMap;

/// Everything the record builders read.
pub struct Dump<'a> {
    pub c: &'a Corpus,
    pub r: &'a Resolved,
    pub l: &'a Lowered,
    pub defs: Vec<Def>,
    /// Def path of defs that the oracle's numbering names (impls, foreign mods): joined by span.
    pub path_override: HashMap<u32, String>,
    paths: RefCell<HashMap<u32, String>>,
    def_of_node: HashMap<u32, u32>,
    ordinals: Vec<u32>,
    /// With oracle numbering known (`path_override` filled), impls it does not list get a key no record can match.
    pub strict_join: bool,
}

impl<'a> Dump<'a> {
    pub fn new(c: &'a Corpus, r: &'a Resolved, l: &'a Lowered, path_override: HashMap<u32, String>) -> Self {
        let defs = r.defs();
        let def_of_node = defs.iter().map(|d| (d.node, d.id)).collect();
        // Ordinal of each def among the earlier defs of its parent with the same kind (impls, foreign mods, fields).
        let mut counts: HashMap<(u32, u32), u32> = HashMap::new();
        let ordinals = defs
            .iter()
            .map(|d| {
                let n = counts.entry((d.parent, d.kind)).or_insert(0);
                *n += 1;
                *n - 1
            })
            .collect();
        Dump { c, r, l, defs, path_override, paths: RefCell::default(), def_of_node, ordinals, strict_join: false }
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
        self.def_of_node.get(&node).copied()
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
        if let Some(p) = self.paths.borrow().get(&d) {
            return p.clone();
        }
        let def = self.defs[d as usize];
        let p = if let Some(o) = self.path_override.get(&d) {
            o.clone()
        } else if def.kind == dk::MOD && def.parent != NONE && self.sym(def.name).starts_with("{block") {
            // The anonymous module that holds the items of a fn body (concorde-expand `block_items`): not in rustc's paths.
            self.path(def.parent)
        } else {
            let label = match def.kind {
                dk::IMPL | dk::FOREIGN_MOD if self.strict_join => format!("{{unjoined#{d}}}"),
                dk::IMPL => format!("{{impl#{}}}", self.ordinal(d)),
                dk::FOREIGN_MOD => format!("{{extern#{}}}", self.ordinal(d)),
                dk::FIELD if def.name == NONE => self.tuple_index(d).to_string(),
                _ => self.sym(def.name),
            };
            if def.parent == NONE { label } else { format!("{}::{}", self.path(def.parent), label) }
        };
        self.paths.borrow_mut().insert(d, p.clone());
        p
    }

    /// Ordinal of an impl / foreign mod among its parent's children of that kind, in def order.
    fn ordinal(&self, d: u32) -> usize {
        self.ordinals[d as usize] as usize
    }

    fn tuple_index(&self, d: u32) -> usize {
        self.ordinals[d as usize] as usize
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
        let d = self.defs[def as usize];
        self.sym(d.name)
    }

    fn parent_def(&self, def: u32) -> u32 {
        self.defs[def as usize].parent
    }

    fn generics_count(&self, def: u32) -> usize {
        let n = self.defs[def as usize].node as usize;
        self.l.ginfo.as_slice()[n][2] as usize
    }
}
