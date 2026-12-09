//! Differential comparison of the GPU AST against `syn` over a set of sources.

use super::dump::Flat;
use super::ours::Ours;
use super::sx::*;
use super::synp::Syn;
use super::{Corpus, Uploaded};
use concorde_gpu::MetalContext;
use concorde_syntax::parse::{ParseLimits, Parser};
use concorde_syntax::tree;
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Result of `syn` on one file: `None` if it rejected the source, else `[attrs, item..]` with a verbatim flag per item.
pub type SynFile = Result<Vec<(S, bool)>, String>;

/// Rewrites the nightly syntax syn cannot parse (`const impl`, `const trait`, `pub impl(..) trait`, `final fn`,
/// `super let`) into the nearest syntax it can, line by line, so the bodies of such files can still be compared.
/// The printers of both sides ignore exactly these qualifiers.
pub fn rewrite_nightly(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        let t = line.trim_start();
        let indent = &line[..line.len() - t.len()];
        let (vis, rest) = if let Some(r) = t.strip_prefix("pub(") {
            match r.find(')') {
                Some(i) => (&t[..4 + i + 1], t[4 + i + 1..].trim_start()),
                None => ("", t),
            }
        } else if let Some(r) = t.strip_prefix("pub ") {
            ("pub", r.trim_start())
        } else {
            ("", t)
        };
        let mut rest = rest.to_string();
        if let Some(r) = rest.strip_prefix("impl(")
            && let Some(i) = r.find(')')
            && ["trait", "unsafe", "const", "auto"].iter().any(|w| r[i + 1..].trim_start().starts_with(w))
        {
            rest = r[i + 1..].trim_start().to_string();
        }
        for (from, to) in [
            ("const unsafe impl", "unsafe impl"),
            ("const unsafe trait", "unsafe trait"),
            ("const impl", "impl"),
            ("const trait", "trait"),
            ("final fn", "fn"),
        ] {
            if rest.starts_with(from) {
                rest = format!("{to}{}", &rest[from.len()..]);
                break;
            }
        }
        if let Some(r) = rest.strip_prefix("super let ") {
            rest = format!("let {r}");
        }
        out.push_str(indent);
        if !vis.is_empty() {
            out.push_str(vis);
            out.push(' ');
        }
        out.push_str(&rest);
    }
    out
}

pub fn syn_print(text: &str, full: bool) -> SynFile {
    let rewritten;
    let (file, text) = match syn::parse_file(text) {
        Ok(f) => (f, text),
        Err(e) => {
            rewritten = rewrite_nightly(text);
            match syn::parse_file(&rewritten) {
                Ok(f) => (f, rewritten.as_str()),
                Err(e2) => {
                    return Err(format!(
                        "{} at {:?} (after rewrite: {} at {:?})",
                        e,
                        e.span().start(),
                        e2,
                        e2.span().start()
                    ));
                }
            }
        }
    };
    let p = Syn::new(text, full);
    let mut out = vec![(p.attrs(&file.attrs), false)];
    for it in &file.items {
        p.verbatim.set(false);
        let s = p.item(it);
        out.push((s, p.verbatim.get()));
    }
    Ok(out)
}

#[derive(Default)]
pub struct Report {
    pub files: usize,
    pub lex_rejected: Vec<PathBuf>,
    pub syn_rejected: Vec<(PathBuf, String)>,
    pub parse_error_files: Vec<(PathBuf, String)>,
    pub files_compared: usize,
    pub items_compared: usize,
    pub items_agree: usize,
    pub items_verbatim: usize,
    pub items_disagree: usize,
    pub count_mismatch_files: Vec<PathBuf>,
    pub categories: BTreeMap<String, (usize, Vec<String>)>,
}

impl Report {
    pub fn summary(&self) -> String {
        let mut s = format!(
            "files {} | proc-macro2 rejected {} | syn rejected {} | our parse errors in {} | compared {} files\n\
             items compared {} : agree {} | partly syn-verbatim (rest agrees) {} | disagree {} | files with item-count mismatch {}\n",
            self.files,
            self.lex_rejected.len(),
            self.syn_rejected.len(),
            self.parse_error_files.len(),
            self.files_compared,
            self.items_compared,
            self.items_agree,
            self.items_verbatim,
            self.items_disagree,
            self.count_mismatch_files.len()
        );
        let mut cats: Vec<_> = self.categories.iter().collect();
        cats.sort_by_key(|(_, (n, _))| std::cmp::Reverse(*n));
        for (c, (n, ex)) in cats.iter().take(30) {
            s.push_str(&format!("  {n:5}  {c}\n"));
            for e in ex.iter().take(2) {
                s.push_str(&format!("          {e}\n"));
            }
        }
        s
    }
}

fn trunc(s: &str, n: usize) -> String {
    if s.len() <= n { s.to_string() } else { format!("{}…", &s[..n]) }
}

pub fn compare(ctx: &MetalContext, parser: &Parser, sources: Vec<(PathBuf, String)>) -> Report {
    compare_with(ctx, parser, sources, false)
}

/// `full`: also parse every body (and the bodies of items inside bodies) and compare them.
pub fn compare_with(ctx: &MetalContext, parser: &Parser, sources: Vec<(PathBuf, String)>, full: bool) -> Report {
    let mut rep = Report { files: sources.len(), ..Default::default() };
    // syn side, in parallel (spans live in thread-local state, so print inside the thread that parsed).
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let chunk = sources.len().div_ceil(threads).max(1);
    let syn_results: Vec<SynFile> = std::thread::scope(|s| {
        let hs: Vec<_> = sources
            .chunks(chunk)
            .map(|c| s.spawn(move || c.iter().map(|(_, t)| syn_print(t, full)).collect::<Vec<_>>()))
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    let paths: Vec<PathBuf> = sources.iter().map(|(p, _)| p.clone()).collect();
    let corpus = Corpus::from_sources(sources);
    rep.lex_rejected = corpus.lex_rejected.clone();
    let up = Uploaded::new(ctx, &corpus);
    let batch = ctx.begin_batch().unwrap();
    let trees = tree::encode_token_trees(ctx, &batch, &up.input()).unwrap();
    batch.commit_and_wait().unwrap();
    let lim = ParseLimits::for_tokens(corpus.n_tokens(), corpus.n_files());
    let mut res = parser.parse(ctx, &trees, &up.input(), lim).unwrap();
    if full {
        let t = std::time::Instant::now();
        let (r, passes) = parser.parse_all_bodies(ctx, &trees, &up.input(), res).unwrap();
        res = r;
        eprintln!("body errors: {} (first: {:?})", res.errors.len(), res.errors.first());
        eprintln!(
            "bodies: {passes} passes, {:.1} ms wall, last pass {:?}",
            t.elapsed().as_secs_f64() * 1e3,
            res.stats.level_bounds
        );
    }
    let mut err_files: BTreeMap<usize, String> = BTreeMap::new();
    for e in &res.errors {
        err_files.entry(e.file).or_insert_with(|| e.message.clone());
    }
    let flat = Flat::new(&res.ast);
    flat.check();
    let ours = Ours { f: &flat, c: &corpus, full };
    // roots by file
    let ft = trees.file_tok.as_slice();
    let mut roots: BTreeMap<usize, usize> = BTreeMap::new();
    let mut i = 0;
    while i < flat.head.len() {
        let file = ft.partition_point(|&s| s <= flat.lo[i]) - 1;
        roots.insert(file, i);
        i += flat.size[i] as usize;
    }
    let syn_by_path: BTreeMap<&PathBuf, &SynFile> = paths.iter().zip(&syn_results).collect();
    for (fi, path) in corpus.files.iter().enumerate() {
        let syn_file = syn_by_path[path];
        let syn_items = match syn_file {
            Ok(v) => v,
            Err(e) => {
                rep.syn_rejected.push((path.clone(), e.clone()));
                continue;
            }
        };
        if let Some(m) = err_files.get(&fi) {
            rep.parse_error_files.push((path.clone(), m.clone()));
            continue;
        }
        rep.files_compared += 1;
        let our_items: Vec<S> = match roots.get(&fi) {
            Some(&r) => match ours.file(r) {
                S::L(v) => v[1..].to_vec(),
                _ => unreachable!(),
            },
            None => vec![node("attrs", vec![])],
        };
        if our_items.len() != syn_items.len() {
            rep.count_mismatch_files.push(path.clone());
            let cat = "file: item count differs".to_string();
            let e = rep.categories.entry(cat).or_default();
            e.0 += 1;
            e.1.push(format!("{}: ours {} items, syn {}", path.display(), our_items.len() - 1, syn_items.len() - 1));
            continue;
        }
        for (j, (o, (s, verb))) in our_items.iter().zip(syn_items).enumerate() {
            rep.items_compared += 1;
            if matches(o, s) {
                if *verb {
                    rep.items_verbatim += 1;
                } else {
                    rep.items_agree += 1;
                }
            } else {
                rep.items_disagree += 1;
                let mut trail = Vec::new();
                let (x, y) = first_diff(o, s, &mut trail).unwrap_or((o, s));
                let cat = format!("{} :: ours {} vs syn {}", trail.join("/"), x.head(), y.head());
                let e = rep.categories.entry(cat).or_default();
                e.0 += 1;
                e.1.push(format!(
                    "{} item {j}: ours {} | syn {}",
                    path.display(),
                    trunc(&x.to_string(), 150),
                    trunc(&y.to_string(), 150)
                ));
            }
        }
    }
    rep
}

pub fn read_sources(paths: &[PathBuf]) -> Vec<(PathBuf, String)> {
    paths.iter().filter_map(|p| std::fs::read_to_string(p).ok().map(|t| (p.clone(), t))).collect()
}
