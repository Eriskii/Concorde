//! Comparison with the rustc oracle (`concorde-oracle --resolve`): module name tables and header paths. Test harness
//! only. See `crates/concorde-oracle/FORMAT.md` for the dump format.

use super::Corpus;
use crate::consts::{NONE, NS_MACRO, NS_TYPE, NS_VALUE, PUBLIC, pf, res, seg, slot};
use crate::output::Def;
use crate::query::Query;
use crate::tables::Resolved;
use concorde_gpu::MetalContext;
use std::collections::{HashMap, HashSet};

/// A resolution in canonical text: `kind def::path` (disambiguators, constructor suffixes and macro `!` removed),
/// `prim u32`, `self_ty ...`, `err`, `local`, `none`.
pub fn canon_res(s: &str) -> String {
    let norm_path = |p: &str| -> String {
        let p = p.trim_end_matches('!');
        p.split("::")
            .map(|seg| match seg.rfind('#') {
                Some(i) if seg[i + 1..].trim_end_matches('}').bytes().all(|b| b.is_ascii_digit()) => {
                    if seg.starts_with('{') { "{anon}" } else { &seg[..i] }
                }
                _ => seg,
            })
            .collect::<Vec<_>>()
            .join("::")
    };
    if let Some(rest) = s.strip_prefix("def:") {
        let (kind, path) = rest.split_once(':').unwrap_or((rest, ""));
        if kind == "ctor" {
            // def:ctor:struct:fn:PATH::{constructor#0}
            let mut it = path.splitn(3, ':');
            let (what, _how, p) = (it.next().unwrap_or(""), it.next(), it.next().unwrap_or(""));
            let p = p.rsplit_once("::{constructor").map(|x| x.0).unwrap_or(p);
            return format!("{what} {}", norm_path(p));
        }
        // `def:macro:bang:PATH` / `def:macro:bang+attr:PATH`: drop the macro flavour.
        let path = if kind.starts_with("macro") && ["bang", "attr", "derive"].iter().any(|f| path.starts_with(f)) {
            path.split_once(':').map(|x| x.1).unwrap_or(path)
        } else {
            path
        };
        let kind = match kind {
            "static_mut" | "nested_static" => "static",
            k if k.starts_with("macro") => "macro",
            k => k,
        };
        return format!("{kind} {}", norm_path(path));
    }
    if let Some(p) = s.strip_prefix("prim:") {
        return format!("prim {p}");
    }
    if s.starts_with("local:") {
        return "local".into();
    }
    s.to_string()
}

/// The same for our `res_text` output (`kind def::path`), whose paths use `{impl#N}` with arena nodes: only the
/// kinds and named paths are compared.
pub fn canon_ours(s: &str) -> String {
    s.to_string()
}

pub struct NameRec {
    pub module: String,
    pub ident: String,
    pub ns: u32,
    pub res: String,
    pub vis: String,
    pub chain: String,
}

pub struct PathRec {
    pub span: String,
    pub ctx: String,
    pub text: String,
    pub res: String,
    pub unresolved: u32,
    pub owner: String,
}

pub struct OracleDump {
    pub names: Vec<NameRec>,
    pub paths: Vec<PathRec>,
}

fn field<'a>(parts: &[&'a str], name: &str) -> &'a str {
    parts.iter().find_map(|p| p.strip_prefix(name).and_then(|r| r.strip_prefix('='))).unwrap_or("")
}

impl OracleDump {
    pub fn parse(text: &str) -> OracleDump {
        let (mut names, mut paths) = (Vec::new(), Vec::new());
        for line in text.lines() {
            let parts: Vec<&str> = line.split('\t').collect();
            match parts.first().copied() {
                Some("name") if parts.len() >= 3 => {
                    let key = parts[1];
                    let (module, ident) = key.rsplit_once("::").unwrap_or(("", key));
                    let ns = match field(&parts[2..], "ns") {
                        "type" => NS_TYPE,
                        "value" => NS_VALUE,
                        _ => NS_MACRO,
                    };
                    names.push(NameRec {
                        module: module.to_string(),
                        ident: ident.to_string(),
                        ns,
                        res: field(&parts[2..], "res").to_string(),
                        vis: field(&parts[2..], "vis").to_string(),
                        chain: field(&parts[2..], "chain").to_string(),
                    });
                }
                Some("path") if parts.len() >= 3 => paths.push(PathRec {
                    span: parts[1].to_string(),
                    ctx: field(&parts[2..], "ctx").to_string(),
                    text: field(&parts[2..], "text").to_string(),
                    res: field(&parts[2..], "res").to_string(),
                    unresolved: field(&parts[2..], "unresolved").parse().unwrap_or(0),
                    owner: field(&parts[2..], "owner").to_string(),
                }),
                _ => {}
            }
        }
        OracleDump { names, paths }
    }
}

/// Result of a comparison: counts and the first mismatches of each class.
#[derive(Default, Debug)]
pub struct Diff {
    pub compared: usize,
    pub matched: usize,
    /// Both resolved, to different things.
    pub wrong: Vec<String>,
    /// We found nothing, rustc's target is not one of our defs (macro-generated).
    pub excused: usize,
    /// We found nothing and rustc's target is a def we know.
    pub missed: Vec<String>,
    /// Not comparable (module or name unknown to us).
    pub skipped: usize,
    pub vis_compared: usize,
    pub vis_wrong: Vec<String>,
}

impl Diff {
    pub fn summary(&self) -> String {
        format!(
            "compared {} matched {} wrong {} missed {} excused(macro-made) {} skipped {}; vis compared {} wrong {}",
            self.compared,
            self.matched,
            self.wrong.len(),
            self.missed.len(),
            self.excused,
            self.skipped,
            self.vis_compared,
            self.vis_wrong.len()
        )
    }
}

/// Module path text (`core::option`) of container `c`, with the crate root named by its crate.
fn cont_path(r: &Resolved, name: &dyn Fn(u32) -> String, c: u32) -> String {
    r.def_path(r.cont_def(c), name)
}

pub struct Compare<'a> {
    pub corpus: &'a Corpus,
    pub r: &'a Resolved,
    pub ctx: &'a MetalContext,
    pub krate: usize,
}

impl Compare<'_> {
    fn name(&self, id: u32) -> String {
        self.corpus.sym_text(id)
    }

    /// Container index by module path text, for the modules of crate `krate`.
    fn modules(&self) -> HashMap<String, u32> {
        let n = &|id| self.name(id);
        let mut m = HashMap::new();
        for c in 0..self.r.n(slot::CONTS) as u32 {
            let d = self.r.def(self.r.cont_def(c));
            if d.kind == crate::consts::dk::MOD && d.krate as usize == self.krate {
                m.insert(cont_path(self.r, n, c), c);
            }
        }
        m
    }

    /// Canonical vis text: `pub` or the module path.
    fn vis_canon(&self, vis: u32) -> String {
        if vis == PUBLIC { "pub".into() } else { cont_path(self.r, &|id| self.name(id), vis) }
    }

    fn oracle_vis_canon(s: &str, module: &str, root: &str) -> String {
        match s {
            "pub" => "pub".into(),
            "pub(crate)" => root.to_string(),
            "priv" => module.to_string(),
            s => s.strip_prefix("pub(in ").and_then(|x| x.strip_suffix(')')).unwrap_or(s).to_string(),
        }
    }

    /// Compares every module name record of the oracle with what our resolver finds for it.
    pub fn names(&self, dump: &OracleDump, limit: usize) -> Diff {
        let mut diff = Diff::default();
        let mods = self.modules();
        let syms = self.corpus.symbols();
        let our_defs: HashSet<String> = {
            let n = &|id| self.name(id);
            (0..self.r.n(slot::DEFS) as u32)
                .map(|d| {
                    canon_res(&format!(
                        "def:{}:{}",
                        crate::consts::dk::NAMES[self.r.def(d).kind as usize],
                        self.r.def_path(d, n)
                    ))
                })
                .collect()
        };
        let root_path = self.corpus.specs[self.krate].name.clone();
        let mut queries = Vec::new();
        let mut recs: Vec<&NameRec> = Vec::new();
        for rec in &dump.names {
            let (Some(&scope), Some(&sym)) = (mods.get(&rec.module), syms.get(rec.ident.as_bytes())) else {
                diff.skipped += 1;
                continue;
            };
            if rec.ident == "_" || rec.res.starts_with("def:use") {
                diff.skipped += 1;
                continue;
            }
            queries.push(Query { segs: vec![seg::SELF_MOD, sym], scope, def: NONE, ns: rec.ns });
            recs.push(rec);
        }
        let results = self.r.query(self.ctx, &self.corpus.input().arena, &queries).expect("query");
        let n = &|id| self.name(id);
        for (rec, q) in recs.iter().zip(&results) {
            diff.compared += 1;
            let want = canon_res(&rec.res);
            let got = if q.res == 0 || res::class(q.res) == res::ERR {
                "none".to_string()
            } else {
                canon_res(&format!("def:{}", self.r.res_text(q.res, n).replacen(' ', ":", 1)))
            };
            let got = if res::class(q.res) == res::PRIM { self.r.res_text(q.res, n) } else { got };
            if got == want {
                diff.matched += 1;
            } else if got == "none" {
                if our_defs.contains(&want) || want.starts_with("prim") {
                    if diff.missed.len() < limit {
                        diff.missed.push(format!("{}::{} ({}): want {want}", rec.module, rec.ident, rec.chain));
                    } else {
                        diff.missed.push(String::new());
                    }
                } else {
                    diff.excused += 1;
                }
            } else if diff.wrong.len() < limit {
                diff.wrong.push(format!(
                    "{}::{} [{}]: got {got}, want {want} ({})",
                    rec.module,
                    rec.ident,
                    Resolved::ns_name(rec.ns),
                    rec.chain
                ));
            } else {
                diff.wrong.push(String::new());
            }
        }
        // Visibilities of explicit entries.
        let by_key: HashMap<(&str, &str, u32), &NameRec> =
            dump.names.iter().map(|r| ((r.module.as_str(), r.ident.as_str(), r.ns), r)).collect();
        let mod_of: HashMap<u32, &str> = mods.iter().map(|(k, v)| (*v, k.as_str())).collect();
        for (c, ns, name, val, vis) in self.r.entries() {
            let (Some(module), true) = (mod_of.get(&c), val != 0 && val != crate::consts::ABSENT && ns != NS_MACRO)
            else {
                continue;
            };
            let ident = self.name(name);
            let Some(rec) = by_key.get(&(*module, ident.as_str(), ns)) else { continue };
            diff.vis_compared += 1;
            let want = Self::oracle_vis_canon(&rec.vis, module, &root_path);
            let got = self.vis_canon(vis);
            if got != want {
                if diff.vis_wrong.len() < limit {
                    diff.vis_wrong
                        .push(format!("{module}::{ident} [{}]: got {got}, want {want}", Resolved::ns_name(ns)));
                } else {
                    diff.vis_wrong.push(String::new());
                }
            }
        }
        diff
    }

    /// Compares header paths by span with the oracle's `path` records of the same crate files.
    pub fn paths(&self, dump: &OracleDump, strip: &str, limit: usize) -> Diff {
        let mut diff = Diff::default();
        let parsed = &self.corpus.parsed;
        let (tlo, thi) = (parsed.ast.tok_lo.as_slice(), parsed.ast.tok_hi.as_slice());
        let (lo, hi) = (parsed.lex.lo.as_slice(), parsed.lex.hi.as_slice());
        let mut want: HashMap<&str, Vec<&PathRec>> = HashMap::new();
        for p in &dump.paths {
            if !p.span.contains('^') && matches!(p.ctx.as_str(), "ty" | "trait_ref") {
                want.entry(p.span.split('@').next().unwrap_or("")).or_default().push(p);
            }
        }
        let n = &|id| self.name(id);
        let our_defs: HashSet<String> = (0..self.r.n(slot::DEFS) as u32)
            .map(|d| {
                canon_res(&format!(
                    "def:{}:{}",
                    crate::consts::dk::NAMES[self.r.def(d).kind as usize],
                    self.r.def_path(d, n)
                ))
            })
            .collect();
        for (node, rs, fl) in self.r.paths() {
            if fl & pf::IN_BODY != 0 {
                continue;
            }
            let (t0, t1) = (tlo[node as usize] as usize, thi[node as usize] as usize);
            let f = parsed.file_tok.partition_point(|&t| t as usize <= t0) - 1;
            let file = parsed.paths[f].to_string_lossy().replace(strip, "");
            let key = format!("{file}:{}-{}", lo[t0] - parsed.file_start[f], hi[t1 - 1] - parsed.file_start[f]);
            let Some(cands) = want.get(key.as_str()) else {
                diff.skipped += 1;
                continue;
            };
            diff.compared += 1;
            let rest = fl & pf::REST_MASK;
            let got = if res::class(rs) == res::ERR || rs == 0 {
                "none".to_string()
            } else if res::class(rs) == res::PRIM {
                self.r.res_text(rs, n)
            } else {
                canon_res(&format!("def:{}", self.r.res_text(rs, n).replacen(' ', ":", 1)))
            };
            let ok = cands.iter().any(|c| {
                let w = canon_res(&c.res);
                (got == w || (got.starts_with("Self") && w.starts_with("self_"))) && c.unresolved == rest
            });
            if ok {
                diff.matched += 1;
            } else if got == "none"
                && !cands.iter().any(|c| our_defs.contains(&canon_res(&c.res)) || c.res.starts_with("prim"))
            {
                diff.excused += 1;
            } else {
                let c = cands[0];
                let msg = format!(
                    "{key} `{}` in {}: got {got} +{rest}, want {} +{}",
                    c.text,
                    c.owner,
                    canon_res(&c.res),
                    c.unresolved
                );
                let v = if got == "none" { &mut diff.missed } else { &mut diff.wrong };
                if v.len() < limit { v.push(msg) } else { v.push(String::new()) }
            }
        }
        diff
    }
}

impl Compare<'_> {
    /// Compares the paths of bodies (`resolve_bodies`) with the oracle's records of the same spans. `got` come from
    /// `Resolved::resolve_bodies`; `local` results match any `local:` of the oracle (the binding identity is checked
    /// by the unit tests).
    pub fn bodies(&self, dump: &OracleDump, got: &[crate::bodies::BodyPath], strip: &str, limit: usize) -> Diff {
        let mut diff = Diff::default();
        let parsed = &self.corpus.parsed;
        let (tlo, thi) = (parsed.ast.tok_lo.as_slice(), parsed.ast.tok_hi.as_slice());
        let (lo, hi) = (parsed.lex.lo.as_slice(), parsed.lex.hi.as_slice());
        let mut want: HashMap<&str, Vec<&PathRec>> = HashMap::new();
        for p in &dump.paths {
            if !p.span.contains('^')
                && matches!(p.ctx.as_str(), "expr" | "struct_expr" | "pat" | "ty" | "trait_ref" | "binding")
            {
                want.entry(p.span.split('@').next().unwrap_or("")).or_default().push(p);
            }
        }
        let n = &|id| self.name(id);
        let our_defs: HashSet<String> = (0..self.r.n(slot::DEFS) as u32)
            .map(|d| {
                canon_res(&format!(
                    "def:{}:{}",
                    crate::consts::dk::NAMES[self.r.def(d).kind as usize],
                    self.r.def_path(d, n)
                ))
            })
            .collect();
        for p in got {
            let (t0, t1) = (tlo[p.node as usize] as usize, thi[p.node as usize] as usize);
            let f = parsed.file_tok.partition_point(|&t| t as usize <= t0) - 1;
            let file = parsed.paths[f].to_string_lossy().replace(strip, "");
            let key = format!("{file}:{}-{}", lo[t0] - parsed.file_start[f], hi[t1 - 1] - parsed.file_start[f]);
            let Some(cands) = want.get(key.as_str()) else {
                diff.skipped += 1;
                continue;
            };
            diff.compared += 1;
            let rest = p.flags & pf::REST_MASK;
            let g = match res::class(p.res) {
                res::LOCAL => "local".to_string(),
                res::ERR => "none".to_string(),
                _ if p.res == 0 => "none".to_string(),
                res::PRIM => self.r.res_text(p.res, n),
                _ => canon_res(&format!("def:{}", self.r.res_text(p.res, n).replacen(' ', ":", 1))),
            };
            let ok = cands.iter().any(|c| {
                let w = canon_res(&c.res);
                (g == w
                    || (g.starts_with("Self") && w.starts_with("self_"))
                    || (g == "none" && (w == "err" || w == "none")))
                    && (c.unresolved == rest || g == "none")
            });
            if ok {
                diff.matched += 1;
            } else if g == "none"
                && !cands.iter().any(|c| {
                    our_defs.contains(&canon_res(&c.res)) || c.res.starts_with("prim") || c.res.starts_with("local")
                })
            {
                diff.excused += 1;
            } else {
                let c = cands[0];
                let msg = format!(
                    "{key} `{}` in {}: got {g} +{rest}, want {} +{}",
                    c.text,
                    c.owner,
                    canon_res(&c.res),
                    c.unresolved
                );
                let v = if g == "none" { &mut diff.missed } else { &mut diff.wrong };
                if v.len() < limit { v.push(msg) } else { v.push(String::new()) }
            }
        }
        diff
    }
}

/// Counts non-empty entries (the lists keep placeholders after `limit` so lengths stay true).
pub fn shown(v: &[String]) -> impl Iterator<Item = &String> {
    v.iter().filter(|s| !s.is_empty())
}

#[allow(dead_code)]
fn _unused(_: &Def) {}
