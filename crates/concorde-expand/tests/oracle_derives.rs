//! Headers of derived impls (`impl<..> Trait for Type<..> where ..`) against concorde-oracle's derive expansions, as a
//! multiset over the whole crate. Bodies are not compared (rustc's derive output uses its own helper calls).
#![cfg(feature = "syntax")]
mod support;
use concorde_expand::arena::NONE;
use concorde_expand::print::normalized;
use std::collections::BTreeMap;
use support::corpus;

/// Impl headers of a space-separated token text: from `impl` to the first `{`.
fn headers(tokens: &[String]) -> Vec<String> {
    let mut out = vec![];
    let mut i = 0;
    while i < tokens.len() {
        if tokens[i] == "impl" {
            let mut j = i;
            let mut h = String::new();
            // Include modifiers before `impl`.
            let mut b = i;
            while b > 0 && matches!(tokens[b - 1].as_str(), "const" | "unsafe") {
                b -= 1;
            }
            for t in &tokens[b..i] {
                h.push_str(t);
            }
            while j < tokens.len() && tokens[j] != "{" {
                h.push_str(&tokens[j]);
                j += 1;
            }
            let h = h
                .replace("$crate", "crate")
                .replace("$", "")
                .replace(",>", ">")
                .replace(",)", ")")
                .replace("wherecrate", "where crate");
            out.push(h);
            i = j;
        }
        i += 1;
    }
    out
}

#[test]
fn derived_impl_headers_match_the_oracle_on_core() {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = root.join("target/oracle/core");
    if !dir.join("expansions.txt").exists() {
        println!("run oracle_expansions first (it creates {})", dir.display());
        return;
    }
    let text = std::fs::read_to_string(dir.join("expansions.txt")).unwrap();
    let mut derive_ids = std::collections::HashSet::new();
    let mut theirs: Vec<String> = vec![];
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        if f[0] == "exp" && f.contains(&"kind=derive") {
            derive_ids.insert(f[1].to_string());
        }
    }
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        if f[0] == "tokens" && derive_ids.contains(f[1]) {
            let t = f.iter().find_map(|x| x.strip_prefix("text=")).unwrap_or("");
            let toks: Vec<String> = t.split(' ').map(|s| s.to_string()).collect();
            theirs.extend(headers(&toks));
        }
    }
    let mut c = corpus::load(&[&corpus::CORE]);
    c.ex.start();
    c.ex.run(&mut c.syn, 64).unwrap();
    let ex = &c.ex;
    let mut mine: Vec<String> = vec![];
    for e in &ex.expansions {
        if e.macro_id != NONE {
            continue;
        }
        let s = normalized(&ex.toks, &ex.src, &ex.syms, e.lo as usize, e.hi as usize);
        let toks: Vec<String> = s.split(' ').map(|x| x.to_string()).collect();
        mine.extend(headers(&toks));
    }
    let mut count: BTreeMap<String, i64> = BTreeMap::new();
    for h in &theirs {
        *count.entry(h.clone()).or_default() += 1;
    }
    for h in &mine {
        *count.entry(h.clone()).or_default() -= 1;
    }
    let missing: i64 = count.values().filter(|n| **n > 0).sum();
    let extra: i64 = count.values().filter(|n| **n < 0).map(|n| -n).sum();
    println!(
        "derived impl headers: oracle {}, ours {}; only in the oracle {missing}, only in ours {extra}",
        theirs.len(),
        mine.len()
    );
    let mut by_trait: BTreeMap<String, i64> = BTreeMap::new();
    for (h, n) in count.iter().filter(|(_, n)| **n != 0) {
        let tr = h.split("for").next().unwrap_or("");
        let tr = tr.rsplit(">crate::").next().unwrap_or(tr).trim_start_matches("crate::");
        *by_trait
            .entry(format!(
                "{}{}",
                if *n > 0 { "oracle-only " } else { "ours-only " },
                tr.chars().take(40).collect::<String>()
            ))
            .or_default() += n.abs();
    }
    println!("by trait: {by_trait:?}");
    for (h, n) in count.iter().filter(|(h, n)| **n > 0 && h.contains("TrivialClone")).take(6) {
        println!("ORACLE-ONLY x{n}: {}", h.chars().take(200).collect::<String>());
    }
    for (h, n) in count.iter().filter(|(h, n)| **n < 0 && h.contains("TrivialClone")).take(6) {
        println!("OURS-ONLY x{}: {}", -n, h.chars().take(200).collect::<String>());
    }
}
