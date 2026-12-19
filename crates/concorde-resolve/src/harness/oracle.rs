//! Comparison with the rustc oracle (`concorde-oracle --resolve`): module name tables and header paths. Test harness
//! only. See `crates/concorde-oracle/FORMAT.md` for the dump format.

use super::Corpus;
use crate::consts::{NONE, NS_MACRO, NS_TYPE, NS_VALUE, PUBLIC, pf, res, seg, slot};
use crate::query::Query;
use crate::tables::Resolved;
use concorde_cpu::{FxMap, FxSet};
use concorde_gpu::MetalContext;

/// A resolution in canonical text: `kind def::path` (disambiguators, constructor suffixes and macro `!` removed),
/// `prim u32`, `self_ty ...`, `err`, `local`, `none`.
pub fn canon_res(s: &str) -> String {
    let norm_path = |p: &str| -> String {
        p.trim_end_matches('!')
            .split("::")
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
            let (what, _, p) = (it.next().unwrap_or(""), it.next(), it.next().unwrap_or(""));
            let p = p.rsplit_once("::{constructor").map_or(p, |x| x.0);
            return format!("{what} {}", norm_path(p));
        }
        // `def:macro:bang:PATH` / `def:macro:bang+attr:PATH`: drop the macro flavour.
        let path = if kind.starts_with("macro") && ["bang", "attr", "derive"].iter().any(|f| path.starts_with(f)) {
            path.split_once(':').map_or(path, |x| x.1)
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
            let f = |k| field(&parts[2..], k);
            match parts.first().copied() {
                Some("name") if parts.len() >= 3 => {
                    let (module, ident) = parts[1].rsplit_once("::").unwrap_or(("", parts[1]));
                    let ns = match f("ns") {
                        "type" => NS_TYPE,
                        "value" => NS_VALUE,
                        _ => NS_MACRO,
                    };
                    names.push(NameRec {
                        module: module.into(),
                        ident: ident.into(),
                        ns,
                        res: f("res").into(),
                        vis: f("vis").into(),
                        chain: f("chain").into(),
                    });
                }
                Some("path") if parts.len() >= 3 => paths.push(PathRec {
                    span: parts[1].into(),
                    ctx: f("ctx").into(),
                    text: f("text").into(),
                    res: f("res").into(),
                    unresolved: f("unresolved").parse().unwrap_or(0),
                    owner: f("owner").into(),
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

fn push_capped(v: &mut Vec<String>, limit: usize, msg: impl FnOnce() -> String) {
    v.push(if v.len() < limit { msg() } else { String::new() });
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

    fn our_defs(&self) -> FxSet<String> {
        let n = &|id| self.name(id);
        (0..self.r.n(slot::DEFS) as u32)
            .map(|d| canon_res(&format!("def:{}:{}", crate::consts::dk::NAMES[self.r.def(d).kind as usize], self.r.def_path(d, n))))
            .collect()
    }

    fn res_canon(&self, rs: u32, with_local: bool) -> String {
        let n = &|id| self.name(id);
        match res::class(rs) {
            res::LOCAL if with_local => "local".into(),
            res::ERR => "none".into(),
            _ if rs == 0 => "none".into(),
            res::PRIM => self.r.res_text(rs, n),
            _ => canon_res(&format!("def:{}", self.r.res_text(rs, n).replacen(' ', ":", 1))),
        }
    }

    /// Container index by module path text, for the modules of crate `krate`.
    fn modules(&self) -> FxMap<String, u32> {
        let n = &|id| self.name(id);
        let mut m = FxMap::default();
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
            "pub(crate)" => root.into(),
            "priv" => module.into(),
            s => s.strip_prefix("pub(in ").and_then(|x| x.strip_suffix(')')).unwrap_or(s).into(),
        }
    }

    /// Compares every module name record of the oracle with what our resolver finds for it.
    pub fn names(&self, dump: &OracleDump, limit: usize) -> Diff {
        let mut diff = Diff::default();
        let mods = self.modules();
        let syms = self.corpus.symbols();
        let our_defs = self.our_defs();
        let root_path = self.corpus.specs[self.krate].name.clone();
        let (mut queries, mut recs) = (Vec::new(), Vec::new());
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
        for (rec, q) in recs.iter().zip(&results) {
            diff.compared += 1;
            let want = canon_res(&rec.res);
            let got = self.res_canon(q.res, false);
            if got == want {
                diff.matched += 1;
            } else if got == "none" {
                if our_defs.contains(&want) || want.starts_with("prim") {
                    push_capped(&mut diff.missed, limit, || format!("{}::{} ({}): want {want}", rec.module, rec.ident, rec.chain));
                } else {
                    diff.excused += 1;
                }
            } else {
                push_capped(&mut diff.wrong, limit, || {
                    format!("{}::{} [{}]: got {got}, want {want} ({})", rec.module, rec.ident, Resolved::ns_name(rec.ns), rec.chain)
                });
            }
        }
        // Visibilities of explicit entries.
        let by_key: FxMap<(&str, &str, u32), &NameRec> =
            dump.names.iter().map(|r| ((r.module.as_str(), r.ident.as_str(), r.ns), r)).collect();
        let mod_of: FxMap<u32, &str> = mods.iter().map(|(k, v)| (*v, k.as_str())).collect();
        for (c, ns, name, val, vis) in self.r.entries() {
            let (Some(module), true) = (mod_of.get(&c), val != 0 && val != crate::consts::ABSENT && ns != NS_MACRO) else {
                continue;
            };
            let ident = self.name(name);
            let Some(rec) = by_key.get(&(*module, ident.as_str(), ns)) else { continue };
            diff.vis_compared += 1;
            let (want, got) = (Self::oracle_vis_canon(&rec.vis, module, &root_path), self.vis_canon(vis));
            if got != want {
                push_capped(&mut diff.vis_wrong, limit, || {
                    format!("{module}::{ident} [{}]: got {got}, want {want}", Resolved::ns_name(ns))
                });
            }
        }
        diff
    }

    fn compare_path_recs(
        &self,
        dump: &OracleDump,
        ctxs: &[&str],
        items: impl Iterator<Item = (u32, u32, u32)>,
        body_mode: bool,
        strip: &str,
        limit: usize,
    ) -> Diff {
        let mut diff = Diff::default();
        let parsed = &self.corpus.parsed;
        let (tlo, thi) = (parsed.ast.tok_lo.as_slice(), parsed.ast.tok_hi.as_slice());
        let (lo, hi) = (parsed.lex.lo.as_slice(), parsed.lex.hi.as_slice());
        let mut want: FxMap<&str, Vec<&PathRec>> = FxMap::default();
        for p in &dump.paths {
            if !p.span.contains('^') && ctxs.contains(&p.ctx.as_str()) {
                want.entry(p.span.split('@').next().unwrap_or("")).or_default().push(p);
            }
        }
        let our_defs = self.our_defs();
        for (node, rs, fl) in items {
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
            let got = self.res_canon(rs, body_mode);
            let ok = cands.iter().any(|c| {
                let w = canon_res(&c.res);
                let res_ok = got == w
                    || (got.starts_with("Self") && w.starts_with("self_"))
                    || (body_mode && got == "none" && (w == "err" || w == "none"));
                res_ok && (c.unresolved == rest || (body_mode && got == "none"))
            });
            if ok {
                diff.matched += 1;
            } else if got == "none"
                && !cands.iter().any(|c| {
                    our_defs.contains(&canon_res(&c.res))
                        || c.res.starts_with("prim")
                        || (body_mode && c.res.starts_with("local"))
                })
            {
                diff.excused += 1;
            } else {
                let c = cands[0];
                let v = if got == "none" { &mut diff.missed } else { &mut diff.wrong };
                push_capped(v, limit, || {
                    format!("{key} `{}` in {}: got {got} +{rest}, want {} +{}", c.text, c.owner, canon_res(&c.res), c.unresolved)
                });
            }
        }
        diff
    }

    /// Compares header paths by span with the oracle's `path` records of the same crate files.
    pub fn paths(&self, dump: &OracleDump, strip: &str, limit: usize) -> Diff {
        let items = self.r.paths().into_iter().filter(|&(_, _, fl)| fl & pf::IN_BODY == 0);
        self.compare_path_recs(dump, &["ty", "trait_ref"], items, false, strip, limit)
    }

    /// Compares the paths of bodies (`resolve_bodies`) with the oracle's records of the same spans. `got` come from
    /// `Resolved::resolve_bodies`; `local` results match any `local:` of the oracle (the binding identity is checked
    /// by the unit tests).
    pub fn bodies(&self, dump: &OracleDump, got: &[crate::bodies::BodyPath], strip: &str, limit: usize) -> Diff {
        let items = got.iter().map(|p| (p.node, p.res, p.flags));
        self.compare_path_recs(
            dump,
            &["expr", "struct_expr", "pat", "ty", "trait_ref", "binding"],
            items,
            true,
            strip,
            limit,
        )
    }
}

/// Counts non-empty entries (the lists keep placeholders after `limit` so lengths stay true).
pub fn shown(v: &[String]) -> impl Iterator<Item = &String> {
    v.iter().filter(|s| !s.is_empty())
}
