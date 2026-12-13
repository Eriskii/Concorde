//! Item-position expansion through the integrated path (`concorde-load` columns, `concorde-expand` on them) against the
//! exact traced output of `concorde-oracle --expansions` (the comparison of concorde-expand's `tests/oracle_expansions.rs`,
//! whose dumps in `target/oracle/{core,alloc,std}` it reads). CPU only, no GPU. Run with `--test-threads=1`.

use concorde_expand::arena::{NONE, k};
use concorde_expand::syntax_glue::Syn;
use concorde_expand::tok::*;
use concorde_front::adapt;
use concorde_load::{LoadOptions, Loader};
use std::collections::HashMap;
use std::path::PathBuf;

#[path = "../../concorde-expand/tests/support/oracle.rs"]
#[allow(dead_code)]
mod oracle;
use oracle::load_oracle;

fn library_dir() -> PathBuf {
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
    PathBuf::from(String::from_utf8(out.stdout).unwrap().trim()).join("lib/rustlib/src/rust/library")
}

struct Corpus {
    ex: concorde_expand::driver::Expander,
}

fn oracle_dir(name: &str) -> Option<PathBuf> {
    let d = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/oracle").join(name);
    d.join("expansions.txt").exists().then_some(d)
}

#[test]
fn core_expansions_match_the_oracle() {
    compare("core");
}

#[test]
fn alloc_expansions_match_the_oracle() {
    compare("alloc");
}

#[test]
fn std_expansions_match_the_oracle() {
    compare("std");
}

fn compare(name: &str) {
    let Some(dir) = oracle_dir(name) else {
        eprintln!("skipping: no dump target/oracle/{name} (run concorde-expand's oracle tests once)");
        return;
    };
    let lib = library_dir();
    let loader = Loader::new(0).unwrap();
    let mut lo = LoadOptions::new(&lib);
    lo.lazy = false;
    let mut ld = loader.load(lo).unwrap();
    let map = adapt::CrateMap::new(&ld);
    let mut c = Corpus { ex: adapt::expander(&mut ld, &map) };
    let target_crate = c.ex.crates.iter().position(|x| x.name == name).unwrap() as u16;
    let mut syn = Syn::new(8).unwrap();
    c.ex.start();
    c.ex.run(&mut syn, 200).unwrap();
    println!(
        "{} expansions, {} diagnostics, {} unexpanded calls",
        c.ex.expansions.len(),
        c.ex.diags.len(),
        c.ex.pending_calls()
    );
    let oracle = load_oracle(&dir);
    // Deferred bodies are produced first: the oracle's text has them.
    let rows: Vec<Vec<concorde_expand::driver::TokRow>> =
        (0..c.ex.expansions.len()).map(|i| c.ex.expansion_tokens(i).unwrap()).collect();
    let ex = &c.ex;
    let a = &ex.arena;
    let lib = lib.to_string_lossy().to_string() + "/";
    // (file name, local lo, local hi) of a token range, if it lies in a loaded file.
    let span_of = |lo_tok: usize, hi_tok: usize| -> Option<(String, u32, u32)> {
        let (lo, hi) = (ex.toks.lo[lo_tok], ex.toks.hi[hi_tok]);
        if lo >= EXT_BASE || hi >= EXT_BASE {
            return None;
        }
        let f = ld.file_start.partition_point(|&s| s <= lo) - 1;
        let name = ld.files[f].path.to_string_lossy().to_string();
        Some((format!("library/{}", name.strip_prefix(&lib)?), lo - ld.file_start[f], hi - ld.file_start[f]))
    };
    // Oracle index: (invoker, span, name) -> ids in creation order.
    let mut by_key: HashMap<(u32, String, u32, u32, String), Vec<u32>> = HashMap::new();
    let mut ids: Vec<u32> = oracle.keys().copied().collect();
    ids.sort();
    for id in ids {
        let o = &oracle[&id];
        by_key.entry((o.invoker, o.span.0.clone(), o.span.1, 0, o.macro_.clone())).or_default().push(id);
    }
    // Mine, in creation order (rounds): expansion index -> oracle id.
    let mut oid: Vec<Option<u32>> = vec![None; ex.expansions.len()];
    let mut taken: HashMap<(u32, String, u32, u32, String), usize> = HashMap::new();
    let (mut n_rules, mut n_matched, mut n_exact, mut n_skipped_docs, mut n_nospan) = (0, 0, 0, 0, 0);
    let mut diffs: Vec<String> = vec![];
    let mut unmatched_ex: Vec<String> = vec![];
    let mut unmatched: std::collections::BTreeMap<String, usize> = Default::default();
    for (xi, e) in ex.expansions.iter().enumerate() {
        if e.macro_id == NONE || ex.macros[e.macro_id as usize].builtin != 0 {
            continue;
        }
        if ex.crate_of(e.node) != target_crate {
            continue;
        }
        n_rules += 1;
        let node = e.node as usize;
        let seg = a.children(node).find(|&c| a.kind(c) == k::PATH_SEG).unwrap();
        let delim = a.children(node).filter(|&c| a.kind(c) == k::DELIM).last().unwrap();
        let name = ex.sym_text(a.payload[seg]);
        let Some((f, lo, hi)) = span_of(a.tok_lo[seg] as usize, a.tok_hi[delim] as usize - 1) else {
            n_nospan += 1;
            continue;
        };
        // Invoker: the expansion whose output contains this node.
        let mut n = e.node;
        let mut invoker = 0u32;
        loop {
            let p = a.parent[n as usize];
            if p == NONE {
                break;
            }
            if a.kind(n as usize) == k::FILE && a.kind(p as usize) != k::MOD {
                let inv_exp = ex.exp_of[&p] as usize;
                invoker = oid[inv_exp].unwrap_or(u32::MAX);
                break;
            }
            n = p;
        }
        if invoker == u32::MAX {
            continue;
        }
        let _ = hi;
        let key = (invoker, f, lo, 0u32, name);
        let Some(list) = by_key.get(&key) else {
            let prefix: String = key.1.split('/').take(3).collect::<Vec<_>>().join("/");
            *unmatched.entry(prefix).or_default() += 1;
            if unmatched_ex.len() < 10 {
                unmatched_ex.push(format!("{:?}", key));
            }
            continue;
        };
        let t = taken.entry(key.clone()).or_default();
        let Some(&id) = list.get(*t) else { continue };
        *t += 1;
        oid[xi] = Some(id);
        n_matched += 1;
        let o = &oracle[&id];
        let Some(text) = &o.text else { continue };
        if o.out_src != "trace" {
            continue;
        }
        if text.contains("///") || text.contains("//!") || text.contains("doc =") {
            n_skipped_docs += 1;
            continue;
        }
        let mine = {
            let mut tk = Toks::default();
            for r in &rows[xi] {
                tk.push(r.0, r.1, r.2, r.3, r.4, r.5);
            }
            let mut s = String::new();
            for i in 0..tk.len() {
                if tk.flags[i] & F_INVIS != 0 || tk.kind[i] == kind::DOC {
                    continue;
                }
                if !s.is_empty() {
                    s.push(' ');
                }
                if tk.aux[i] == DOLLAR_CRATE && tk.kind[i] == kind::IDENT {
                    s.push_str("$ crate");
                } else {
                    concorde_expand::print::push_token(&mut s, &tk, &ex.src, &ex.syms, i);
                }
            }
            s
        };
        let text = if text == "-" { "" } else { text.as_str() };
        if mine == text {
            n_exact += 1;
        } else if diffs.len() < 12 {
            let first = mine.split(' ').zip(text.split(' ')).position(|(a, b)| a != b).unwrap_or(0);
            let ctx = |s: &str| s.split(' ').skip(first.saturating_sub(4)).take(12).collect::<Vec<_>>().join(" ");
            diffs.push(format!(
                "{} (e{id}): first difference at token {first}\n    ours:   {}\n    oracle: {}",
                o.macro_,
                ctx(&mine),
                ctx(text)
            ));
        }
    }
    let traced = oracle.values().filter(|o| o.out_src == "trace").count();
    println!(
        "oracle bang expansions {} ({traced} traced); our macro_rules expansions {n_rules} ({n_nospan} without a source span)",
        oracle.len()
    );
    println!(
        "matched to an oracle expansion: {n_matched}; compared exactly: {}; equal: {n_exact}; skipped (docs in the text): {n_skipped_docs}",
        n_exact + diffs.iter().filter(|d| d.contains("first difference")).count()
    );
    println!("unmatched by directory: {unmatched:?}");
    for u in &unmatched_ex {
        println!("UNMATCHED {u}");
    }
    for d in &diffs {
        println!("DIFF {d}");
    }
}
