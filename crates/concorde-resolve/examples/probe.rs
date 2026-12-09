//! Loads std crates with the harness and runs the header resolution, printing counts and timings.
//! `cargo run --release -p concorde-resolve --example probe -- [crate names..]` (default: core).

use concorde_resolve::consts::{slot, st};
use concorde_resolve::harness::{Corpus, Stack, stdgraph};
use std::time::Instant;

fn main() {
    let names: Vec<String> = std::env::args().skip(1).collect();
    let names: Vec<&str> = if names.is_empty() { vec!["core"] } else { names.iter().map(String::as_str).collect() };
    let stack = Stack::new().unwrap();
    let t = Instant::now();
    let corpus = Corpus::build(&stack, stdgraph::std_graph(Some(&names))).unwrap();
    println!(
        "loaded {} files, {} tokens, {} nodes, {} dead roots, {} mod files in {:.0} ms",
        corpus.parsed.paths.len(),
        corpus.parsed.n_tokens(),
        corpus.parsed.ast.n_nodes,
        corpus.n_dead_roots,
        corpus.mod_files.len(),
        t.elapsed().as_secs_f64() * 1e3
    );
    let input = corpus.input();
    let t = Instant::now();
    let r = concorde_resolve::resolve_headers(&stack.ctx, &input).unwrap();
    println!("resolved in {:.2} ms wall, gpu {:?}", t.elapsed().as_secs_f64() * 1e3, r.stats.gpu_ms);
    let c = r.counts.as_slice();
    println!(
        "items {} paths {} defs {} conts {} imports {} (real {}) globs {} entries {}",
        c[slot::ITEMS],
        c[slot::PATHS],
        c[slot::DEFS],
        c[slot::CONTS],
        c[slot::IMPORTS],
        c[slot::IMP_REAL],
        c[slot::GLOBS],
        c[slot::ENTRIES]
    );
    let name = |id: u32| corpus.sym_text(id);
    let show: usize = std::env::var("SHOW").ok().and_then(|v| v.parse().ok()).unwrap_or(25);
    let mut shown = 0;
    for imp in r.imports() {
        let glob = imp.flags & concorde_resolve::consts::imp::GLOB != 0;
        if !imp.done && shown < show {
            shown += 1;
            let m = r.def_path(r.cont_def(imp.module), &name);
            println!(
                "PENDING in {m}: use {}{} (flags {})",
                r.segs_text(&imp.segs, &name),
                if glob { "::*" } else { "" },
                imp.flags
            );
        }
        let failed = if glob {
            imp.res[0] == concorde_resolve::consts::NONE || imp.res[0] == 0
        } else {
            imp.res.iter().all(|&x| x == 0 || x == concorde_resolve::consts::ABSENT)
        };
        if failed && shown < show {
            shown += 1;
            let m = r.def_path(r.cont_def(imp.module), &name);
            println!(
                "UNRESOLVED in {m}: use {}{} (flags {})",
                r.segs_text(&imp.segs, &name),
                if glob { "::*" } else { "" },
                imp.flags
            );
        }
    }
    {
        use concorde_resolve::consts::{pf, res};
        let paths = r.paths();
        let (mut ok, mut partial, mut unres, mut body, mut private) = (0, 0, 0, 0, 0);
        for &(_, rs, fl) in &paths {
            if fl & pf::IN_BODY != 0 {
                body += 1
            } else if res::class(rs) == res::ERR || rs == 0 && fl & pf::QSELF == 0 {
                unres += 1
            } else if fl & pf::REST_MASK != 0 {
                partial += 1
            } else {
                ok += 1
            }
            if fl & pf::PRIVATE != 0 {
                private += 1
            }
        }
        println!(
            "header paths {}: resolved {ok}, partial (type-relative) {partial}, unresolved {unres}, in bodies {body}, private {private}",
            paths.len()
        );
        let want: usize = std::env::var("PATHS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let mut shown = 0;
        for &(node, rs, fl) in &paths {
            if shown >= want {
                break;
            }
            let bad = res::class(rs) == res::ERR || rs == 0;
            if std::env::var_os("BADPATHS").is_some() && !bad {
                continue;
            }
            shown += 1;
            let toks = corpus.parsed.ast.tok_lo.as_slice()[node as usize] as usize
                ..corpus.parsed.ast.tok_hi.as_slice()[node as usize] as usize;
            let text: String = toks.take(14).map(|t| corpus.parsed.tok_text(t)).collect::<Vec<_>>().join(" ");
            println!(
                "PATH [{}] -> {} (rest {}, flags {:#x})",
                text,
                r.res_text(rs, &name),
                fl & pf::REST_MASK,
                fl & !pf::REST_MASK
            );
        }
    }
    let s = r.status.as_slice();
    println!(
        "overflow {} unresolved {} ambiguous {} dups {} depth_ovf {} private {} rounds {} lenient {}",
        s[st::OVERFLOW],
        s[st::UNRESOLVED],
        s[st::AMBIGUOUS],
        s[st::DUPLICATES],
        s[st::DEPTH_OVERFLOW],
        s[st::PRIVATE],
        r.stats.rounds,
        r.stats.lenient_pass
    );
}

#[allow(dead_code)]
fn unused() {}
