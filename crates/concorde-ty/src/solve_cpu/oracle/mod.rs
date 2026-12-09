//! The comparison of the CPU solver with rustc: harvested `instances` records (`concorde-oracle --instances`) are parsed
//! into goals, solved, and compared line by line; every disagreement lands in a category with examples. See
//! `crates/concorde-oracle/FORMAT.md` ("instances") for the records.

mod ast;
mod build;
mod compare;
pub mod parse;
mod report;

use crate::dump::{Dump, OracleItems};
use crate::print::{Names, Printer};
use crate::solve_cpu::{Solver, Tcx, World};
use concorde_resolve::consts::dk;
use parse::Paths;
use std::collections::{HashMap, HashSet};

pub use report::Report;

/// One `instances` record.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Rec {
    pub tag: String,
    pub key: String,
    pub fields: Vec<(String, String)>,
}

impl Rec {
    pub fn field(&self, n: &str) -> &str {
        self.fields.iter().find(|(k, _)| k == n).map(|(_, v)| v.as_str()).unwrap_or("-")
    }
}

pub fn parse_records(text: &str) -> Vec<Rec> {
    text.lines()
        .filter_map(|l| {
            let mut it = l.split('\t');
            let (tag, key) = (it.next()?, it.next()?);
            let fields = it.filter_map(|f| f.split_once('=')).map(|(a, b)| (a.to_string(), b.to_string())).collect();
            Some(Rec { tag: tag.into(), key: key.into(), fields })
        })
        .collect()
}

/// Def paths of the world in the oracle's spelling.
pub struct PathMap {
    names: HashMap<String, Vec<u32>>,
    kinds: Vec<u32>,
    /// Closure types of the `closure` records by text: (stand-in def, kind, signature, upvars).
    closures: HashMap<String, (u32, u32, String, String)>,
    /// Paths of the stand-in defs (`base + i`).
    pub fake_paths: Vec<String>,
    base: u32,
}

impl PathMap {
    pub fn new(d: &Dump<'_>) -> PathMap {
        let mut names: HashMap<String, Vec<u32>> = HashMap::new();
        let mut kinds = vec![0; d.defs.len()];
        for def in &d.defs {
            kinds[def.id as usize] = def.kind;
            if def.node != u32::MAX && def.kind != dk::MACRO && def.kind != dk::MOD {
                names.entry(d.path(def.id)).or_default().push(def.id);
            }
        }
        let base = d.defs.len() as u32;
        PathMap { names, kinds, closures: HashMap::new(), fake_paths: Vec::new(), base }
    }

    /// Registers the `closure` records: each closure gets a stand-in def (only its identity and a path matter).
    pub fn add_closures(&mut self, recs: &[Rec]) {
        for r in recs.iter().filter(|r| r.tag == "closure") {
            if self.closures.contains_key(&r.key) {
                continue;
            }
            let kind = match r.field("kind") {
                "Fn" => 0,
                "FnMut" => 1,
                _ => 2,
            };
            let inner = r.key.strip_prefix("{closure ").and_then(|t| t.strip_suffix('}')).unwrap_or(&r.key);
            let (mut depth, mut cut) = (0, inner.len());
            for (i, c) in inner.char_indices() {
                match c {
                    '{' => depth += 1,
                    '}' => depth -= 1,
                    '<' if depth == 0 => {
                        cut = i;
                        break;
                    }
                    _ => {}
                }
            }
            let id = self.base + self.fake_paths.len() as u32;
            self.fake_paths.push(inner[..cut].to_string());
            self.closures.insert(r.key.clone(), (id, kind, r.field("sig").to_string(), r.field("upvars").to_string()));
        }
    }
}

impl Paths for PathMap {
    fn adt(&self, path: &str) -> Option<(u32, bool)> {
        let v = self.names.get(path)?;
        v.iter()
            .find(|&&d| matches!(self.kinds[d as usize], dk::STRUCT | dk::ENUM | dk::UNION))
            .map(|&d| (d, false))
            .or_else(|| v.iter().find(|&&d| self.kinds[d as usize] == dk::FOREIGN_TY).map(|&d| (d, true)))
    }

    fn closure(&self, text: &str) -> Option<(u32, u32, String, String)> {
        self.closures.get(text).cloned()
    }

    fn def(&self, path: &str) -> Option<u32> {
        let v = self.names.get(path)?;
        let rank = |k: u32| match k {
            dk::TRAIT => 0,
            dk::ASSOC_TY | dk::ASSOC_FN | dk::ASSOC_CONST => 1,
            dk::FN => 2,
            _ => 3,
        };
        v.iter().copied().min_by_key(|&d| rank(self.kinds[d as usize]))
    }
}

pub struct Harness<'a> {
    pub d: &'a Dump<'a>,
    pub w: &'a World,
    pub paths: PathMap,
    pub s: Solver<'a>,
    pub macro_made: HashSet<String>,
    pub(crate) sel_macro: HashSet<String>,
    /// Traits that have a macro-made impl in the oracle's records (their impls are missing from our headers).
    pub(crate) macro_traits: HashSet<u32>,
    pub missing: HashMap<String, usize>,
    /// The goals of the last run: (kind 0 call / 1 select / 2 project, def, arguments), for benchmarks.
    pub solved: Vec<(u8, u32, Vec<u32>)>,
}

impl<'a> Harness<'a> {
    pub fn new(d: &'a Dump<'a>, w: &'a World, items: &OracleItems) -> Harness<'a> {
        let il = &d.l.interner;
        let tcx = Tcx::from_view(il.view(), il.pool_words());
        Harness {
            d,
            w,
            paths: PathMap::new(d),
            s: Solver::new(w, tcx),
            macro_made: items.macro_made.clone(),
            sel_macro: HashSet::new(),
            macro_traits: HashSet::new(),
            missing: HashMap::new(),
            solved: Vec::new(),
        }
    }

    pub(crate) fn path_of(&self, def: u32) -> String {
        self.names().def_path(def)
    }

    pub(crate) fn names(&self) -> HNames<'_> {
        HNames { d: self.d, base: self.d.defs.len() as u32, fake: &self.paths.fake_paths }
    }

    pub(crate) fn printer<'b>(&'b self, names: &'b HNames<'b>) -> Printer<'b> {
        Printer::new(self.s.tcx.view(), names)
    }

    pub(crate) fn list_text(&self, list: u32) -> String {
        let n = self.names();
        let p = self.printer(&n);
        let mut s = String::new();
        for (i, &e) in self.s.tcx.list(list).iter().enumerate() {
            if i > 0 {
                s += ", ";
            }
            p.arg(e, &mut s);
        }
        if s.is_empty() { "-".into() } else { s }
    }

    pub(crate) fn instance_text(&self, def: u32, args: &[u32]) -> String {
        let n = self.names();
        let p = self.printer(&n);
        let mut s = self.path_of(def);
        if !args.is_empty() {
            s += "<";
            for (i, &e) in args.iter().enumerate() {
                if i > 0 {
                    s += ", ";
                }
                p.arg(e, &mut s);
            }
            s += ">";
        }
        s
    }

    pub(crate) fn oracle_impl_macro(&self, r: &Rec) -> bool {
        let imp = r.field("impl");
        imp != "-" && self.macro_made.contains(imp)
    }
}

/// Names for the printer: the dump's, plus the stand-in defs of closures.
pub struct HNames<'a> {
    d: &'a Dump<'a>,
    base: u32,
    fake: &'a [String],
}

impl Names for HNames<'_> {
    fn sym(&self, sym: u32) -> String {
        self.d.sym(sym)
    }

    fn def_path(&self, def: u32) -> String {
        if def >= self.base {
            self.fake.get((def - self.base) as usize).cloned().unwrap_or_default()
        } else {
            self.d.path(def)
        }
    }

    fn def_name(&self, def: u32) -> String {
        if def >= self.base { self.def_path(def) } else { self.d.def_name(def) }
    }

    fn parent_def(&self, def: u32) -> u32 {
        if def >= self.base { def } else { self.d.parent_def(def) }
    }

    fn generics_count(&self, def: u32) -> usize {
        if def >= self.base { 0 } else { self.d.generics_count(def) }
    }
}
