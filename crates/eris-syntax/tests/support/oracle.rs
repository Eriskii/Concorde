//! Differential comparison of the GPU AST against `syn` over a set of sources.

use super::dump::Flat;
use super::ours::Ours;
use super::sx::*;
use super::synp::Syn;
use super::{Corpus, Uploaded};
use eris_gpu::MetalContext;
use eris_syntax::parse::{ParseLimits, Parser};
use eris_syntax::tree;
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Result of `syn` on one file: `None` if it rejected the source, else `[attrs, item..]` with a verbatim flag per item.
pub type SynFile = Result<Vec<(S, bool)>, String>;

pub fn syn_print(text: &str) -> SynFile {
    let file = syn::parse_file(text).map_err(|e| format!("{} at {:?}", e, e.span().start()))?;
    let p = Syn { text, verbatim: Default::default() };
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
             items compared {} : agree {} | syn-verbatim skipped {} | disagree {} | files with item-count mismatch {}\n",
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
    let mut rep = Report { files: sources.len(), ..Default::default() };
    // syn side, in parallel (spans live in thread-local state, so print inside the thread that parsed).
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let chunk = sources.len().div_ceil(threads).max(1);
    let syn_results: Vec<SynFile> = std::thread::scope(|s| {
        let hs: Vec<_> = sources
            .chunks(chunk)
            .map(|c| s.spawn(move || c.iter().map(|(_, t)| syn_print(t)).collect::<Vec<_>>()))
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
    let res = parser.parse(ctx, &trees, &up.input(), lim).unwrap();
    let mut err_files: BTreeMap<usize, String> = BTreeMap::new();
    for e in &res.errors {
        err_files.entry(e.file).or_insert_with(|| e.message.clone());
    }
    let flat = Flat::new(&res.ast);
    let ours = Ours { f: &flat, c: &corpus };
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
            if *verb {
                rep.items_verbatim += 1;
            } else if o == s {
                rep.items_agree += 1;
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
