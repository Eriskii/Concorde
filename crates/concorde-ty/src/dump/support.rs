//! The span join with the oracle's `items` dump: our defs get the oracle's numbering of anonymous path segments
//! (`{impl#N}`), and items the oracle has but we do not (macro-made, inside bodies) are told apart.

use super::Dump;
use concorde_resolve::consts::{NONE, dk};
use std::collections::HashMap;

/// `span -> [(def path, kind)]` of the oracle's `items` records (macro-made ones, whose spans carry `^`, left out).
pub struct OracleItems {
    pub by_span: HashMap<String, Vec<(String, String)>>,
    /// Paths of macro-made items (spans with `^`).
    pub macro_made: std::collections::HashSet<String>,
}

fn field<'a>(parts: &[&'a str], name: &str) -> &'a str {
    parts.iter().find_map(|p| p.strip_prefix(name).and_then(|r| r.strip_prefix('='))).unwrap_or("")
}

impl OracleItems {
    pub fn parse(text: &str) -> OracleItems {
        let mut by_span: HashMap<String, Vec<(String, String)>> = HashMap::new();
        let mut macro_made = std::collections::HashSet::new();
        for line in text.lines() {
            let parts: Vec<&str> = line.split('\t').collect();
            if parts.first() != Some(&"def") || parts.len() < 3 {
                continue;
            }
            let span = field(&parts[2..], "span");
            let key = span.split('@').next().unwrap_or("");
            if key.contains('^') {
                macro_made.insert(parts[1].to_string());
                continue;
            }
            by_span
                .entry(key.to_string())
                .or_default()
                .push((parts[1].to_string(), field(&parts[2..], "kind").to_string()));
        }
        OracleItems { by_span, macro_made }
    }
}

/// The oracle kind string(s) our def kind can match.
fn kind_matches(kind: u32, oracle: &str) -> bool {
    match kind {
        dk::IMPL => oracle.starts_with("impl"),
        dk::FOREIGN_MOD => oracle == "foreign_mod",
        dk::STATIC => oracle.starts_with("static") || oracle == "nested_static",
        dk::STRUCT => oracle == "struct",
        dk::VARIANT => oracle == "variant",
        k => oracle == dk::NAMES[k as usize],
    }
}

impl<'a> Dump<'a> {
    /// First token of an item proper (after attributes and doc comments).
    pub fn item_start_tok(&self, node: u32) -> u32 {
        let ast = &self.c.parsed.ast;
        let (tlo, thi) = (ast.tok_lo.as_slice(), ast.tok_hi.as_slice());
        let mut t = tlo[node as usize];
        for ch in self.children(node) {
            if self.kind(ch) == concorde_syntax::ast::ATTR {
                t = t.max(thi[ch as usize]);
            } else {
                break;
            }
        }
        let kinds = self.c.parsed.lex.kind.as_slice();
        while t < thi[node as usize] && kinds[t as usize] == 19 {
            t += 1;
        }
        t
    }

    /// `FILE:LO-HI` of an item in the oracle's spelling, `strip` removed from file names.
    pub fn span_key(&self, node: u32, strip: &str) -> String {
        let p = &self.c.parsed;
        let (t0, t1) = (self.item_start_tok(node) as usize, p.ast.tok_hi.as_slice()[node as usize] as usize);
        let f = p.file_tok.partition_point(|&t| t as usize <= t0) - 1;
        let (lo, hi) = (p.lex.lo.as_slice(), p.lex.hi.as_slice());
        let file = p.paths[f].to_string_lossy().replace(strip, "");
        format!("{file}:{}-{}", lo[t0] - p.file_start[f], hi[t1 - 1] - p.file_start[f])
    }

    /// For every def of crate `krate` whose span matches an oracle def of the same kind: the oracle's path.
    pub fn join_paths(&self, items: &OracleItems, krate: u32, strip: &str) -> HashMap<u32, String> {
        let mut m = HashMap::new();
        for d in &self.defs {
            if d.krate != krate || d.node == NONE || !matches!(d.kind, dk::IMPL | dk::FOREIGN_MOD) {
                continue;
            }
            let key = self.span_key(d.node, strip);
            if let Some(c) = items.by_span.get(&key)
                && let Some((p, _)) = c.iter().find(|(_, k)| kind_matches(d.kind, k))
            {
                m.insert(d.id, p.clone());
            }
        }
        m
    }

    /// Whether the oracle has an item at our def's span (i.e. it is not something only we have).
    pub fn has_oracle_item(&self, d: u32, items: &OracleItems, strip: &str) -> bool {
        let def = self.defs[d as usize];
        items.by_span.contains_key(&self.span_key(def.node, strip))
    }
}
