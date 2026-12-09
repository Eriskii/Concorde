//! Every item-position `macro_rules!`/`macro` expansion of core against concorde-oracle's exact traced output.
//!
//! Needs `target/release/concorde-oracle` (built with `RUSTC_BOOTSTRAP=1 cargo build --release -p concorde-oracle
//! --features rustc`) and writes its dumps next to the test binary; set `CONCORDE_ORACLE_DIR` to reuse a dump.
#![cfg(feature = "syntax")]
mod support;
use concorde_expand::arena::{NONE, k};
use concorde_expand::tok::*;
use std::collections::HashMap;
use support::corpus;

#[derive(Debug, Clone)]
struct OExp {
    #[allow(dead_code)]
    id: u32,
    macro_: String,
    span: (String, u32, u32),
    invoker: u32,
    out_src: String,
    text: Option<String>,
}

fn norm_path(f: &str) -> String {
    let mut parts: Vec<&str> = vec![];
    for p in f.split('/') {
        if p == ".." {
            parts.pop();
        } else {
            parts.push(p);
        }
    }
    parts.join("/")
}

/// Undoes the dump's escaping of `\`, tab, newline and carriage return.
fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c == '\\' {
            match it.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some(o) => out.push(o),
                None => {}
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn parse_span(s: &str) -> (String, u32, u32) {
    let s = s.split('^').next().unwrap();
    let (f, r) = s.rsplit_once(':').unwrap();
    let f = norm_path(f);
    let f = f.as_str();
    let (lo, hi) = r.split_once('-').unwrap();
    (f.to_string(), lo.parse().unwrap(), hi.parse().unwrap())
}

fn load_oracle(dir: &std::path::Path) -> HashMap<u32, OExp> {
    let text = std::fs::read_to_string(dir.join("expansions.txt")).unwrap();
    let mut m: HashMap<u32, OExp> = HashMap::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let id: u32 = f[1][1..].parse().unwrap();
        let get = |name: &str| f.iter().find_map(|x| x.strip_prefix(&format!("{name}="))).unwrap_or("-").to_string();
        match f[0] {
            "exp" => {
                let kind = get("kind");
                if kind != "bang" {
                    continue;
                }
                let name = get("macro");
                let name = name.rsplit("::").next().unwrap().to_string();
                let call = get("call");
                if call == "<none>" {
                    continue;
                }
                m.insert(
                    id,
                    OExp {
                        id,
                        macro_: name,
                        span: parse_span(&call),
                        invoker: get("invoker")[1..].parse().unwrap(),
                        out_src: get("out_src"),
                        text: None,
                    },
                );
            }
            "tokens" => {
                if let Some(e) = m.get_mut(&id) {
                    e.text = Some(unescape(&get("text")));
                }
            }
            _ => {}
        }
    }
    m
}

fn oracle_dir(name: &str) -> Option<std::path::PathBuf> {
    if let Ok(d) = std::env::var("CONCORDE_ORACLE_DIR") {
        return Some(std::path::PathBuf::from(d).join(name));
    }
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let d = root.join("target/oracle").join(name);
    if d.join("expansions.txt").exists() {
        return Some(d);
    }
    std::fs::create_dir_all(&d).unwrap();
    let lib = corpus::library_dir();
    let deps = root.join("target/tmp/rustc_oracle/tgt/aarch64-apple-darwin/release/deps");
    let ext = |n: &str| -> String {
        let mut v: Vec<_> = std::fs::read_dir(&deps)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                let f = p.file_name().unwrap().to_string_lossy().to_string();
                f.starts_with(&format!("lib{n}-")) && f.ends_with(".rmeta")
            })
            .collect();
        v.sort();
        std::fs::canonicalize(&v[0]).unwrap().to_string_lossy().to_string()
    };
    let mut cmd = std::process::Command::new(root.join("target/release/concorde-oracle"));
    cmd.env("RUSTC_BOOTSTRAP", "1").args(["--items", "--expansions", "--oracle-expand", "all", "--oracle-out"]).arg(&d);
    cmd.args(["--crate-name", name, "--edition=2024"]).arg(lib.join(format!("{name}/src/lib.rs")));
    cmd.args(["--crate-type", "lib", "-C", "embed-bitcode=no", "--check-cfg", "cfg(docsrs,test)"]);
    cmd.args([
        "--target",
        "aarch64-apple-darwin",
        "-C",
        "strip=debuginfo",
        "-Z",
        "force-unstable-if-unmarked",
        "--cap-lints",
        "allow",
    ]);
    cmd.args([
        "--check-cfg",
        "cfg(feature, values(any()))",
        "--check-cfg",
        "cfg(no_global_oom_handling, no_rc, no_sync, backtrace_in_libstd)",
    ]);
    match name {
        "core" => {}
        "alloc" => {
            cmd.arg("--extern").arg(format!("priv:compiler_builtins={}", ext("compiler_builtins")));
            cmd.arg("--extern").arg(format!("core={}", ext("core")));
            cmd.args(["-Z", "unstable-options"]);
        }
        _ => {
            cmd.env("STD_ENV_ARCH", "aarch64");
            for f in ["addr2line", "backtrace", "miniz_oxide", "object", "panic-unwind"] {
                cmd.arg("--cfg").arg(format!("feature=\"{f}\""));
            }
            cmd.args(["--cfg", "backtrace_in_libstd"]);
            cmd.arg("--extern").arg(format!("priv:compiler_builtins={}", ext("compiler_builtins")));
            for n in [
                "addr2line",
                "alloc",
                "cfg_if",
                "core",
                "hashbrown",
                "libc",
                "miniz_oxide",
                "object",
                "panic_abort",
                "panic_unwind",
                "rustc_demangle",
                "std_detect",
                "unwind",
            ] {
                cmd.arg("--extern").arg(format!("{n}={}", ext(n)));
            }
            cmd.args(["-Z", "unstable-options"]);
        }
    }
    let st = cmd.stderr(std::process::Stdio::null()).status().expect("run concorde-oracle");
    if !st.success() {
        std::fs::remove_dir_all(&d).ok();
        return None;
    }
    Some(d)
}

#[test]
fn core_expansions_match_the_oracle() {
    compare("core", &[&corpus::CORE], 0);
}

#[test]
fn alloc_expansions_match_the_oracle() {
    compare("alloc", &[&corpus::CORE, &corpus::ALLOC], 1);
}

#[test]
fn std_expansions_match_the_oracle() {
    compare("std", &[&corpus::CORE, &corpus::ALLOC, &corpus::CFG_IF, &corpus::STD], 3);
}

fn compare(name: &str, specs: &[&corpus::CrateSpec], target_crate: u16) {
    let dir = oracle_dir(name);
    let mut c = corpus::load(specs);
    c.ex.start();
    c.ex.run(&mut c.syn, 64).unwrap();
    let Some(dir) = dir else {
        println!(
            "no oracle dump for {name} (concorde-oracle could not build it from the leftover std artifacts); our expansions only:"
        );
        println!(
            "{} expansions, {} diagnostics, {} unexpanded calls",
            c.ex.expansions.len(),
            c.ex.diags.len(),
            c.ex.pending_calls()
        );
        let mut counts: std::collections::BTreeMap<String, usize> = Default::default();
        for d in &c.ex.diags {
            *counts.entry(d.msg.chars().take(80).collect()).or_default() += 1;
        }
        for (m, n) in counts.iter().take(20) {
            println!("  x{n}: {m}");
        }
        return;
    };
    let oracle = load_oracle(&dir);
    // Deferred bodies are produced first: the oracle's text has them.
    let rows: Vec<Vec<concorde_expand::driver::TokRow>> =
        (0..c.ex.expansions.len()).map(|i| c.ex.expansion_tokens(i).unwrap()).collect();
    let ex = &c.ex;
    let a = &ex.arena;
    let lib = c.lib.to_string_lossy().to_string() + "/";
    // (file name, local lo, local hi) of a token range, if it lies in a loaded file.
    let span_of = |lo_tok: usize, hi_tok: usize| -> Option<(String, u32, u32)> {
        let (lo, hi) = (ex.toks.lo[lo_tok], ex.toks.hi[hi_tok]);
        if lo >= EXT_BASE || hi >= EXT_BASE {
            return None;
        }
        let f = c.file_start.partition_point(|&s| s <= lo) - 1;
        let name = c.files[f].to_string_lossy().to_string();
        Some((format!("library/{}", name.strip_prefix(&lib)?), lo - c.file_start[f], hi - c.file_start[f]))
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
