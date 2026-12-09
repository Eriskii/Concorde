//! `concorde-oracle --typeck` records, parsed for the comparison.

use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug)]
pub struct ORec {
    pub kind: String,
    pub ty: String,
    pub macro_made: bool,
    pub tag: &'static str,
}

#[derive(Clone, Debug, Default)]
pub struct OCallee {
    pub kind: String,
    pub def: String,
    pub args: String,
}

#[derive(Default, Debug)]
pub struct OBody {
    pub kind: String,
    pub nodes: usize,
    pub errors: bool,
    /// Span key (`file:lo-hi`) -> expression / pattern records.
    pub recs: HashMap<String, Vec<ORec>>,
    pub callees: HashMap<String, Vec<OCallee>>,
    pub adjusts: HashMap<String, Vec<String>>,
    /// Closure def path -> inferred kind (`Fn`, `FnMut`, `FnOnce`).
    pub closures: HashMap<String, String>,
    /// Closure def path -> captures `(place, kind, type)` in order.
    pub captures: HashMap<String, Vec<(String, String, String)>>,
}

pub fn strip_ctor(s: &str) -> String {
    s.replace("::{constructor#0}", "")
}

fn split_key(key: &str) -> Option<(&str, String, bool)> {
    let (body, rest) = key.split_once('@')?;
    let span = rest.split('@').next()?;
    let (span, mac) = match span.split_once('^') {
        Some((s, _)) => (s, true),
        None => (span, false),
    };
    Some((body, span.replace("library/core/src/../../", "library/"), mac))
}

/// Paths of bodies worth trying: fns without errors with at most `max_nodes` typed nodes.
pub fn select(text: &str, max_nodes: usize) -> Vec<(String, usize)> {
    let mut v = vec![];
    for l in text.lines() {
        if !l.starts_with("body\t") {
            continue;
        }
        let f: Vec<&str> = l.split('\t').collect();
        if f.len() < 5 || !(f[2] == "kind=fn" || f[2] == "kind=assoc_fn") || f[4] != "errors=false" {
            continue;
        }
        let nodes: usize = f[3].trim_start_matches("nodes=").parse().unwrap_or(usize::MAX);
        if nodes <= max_nodes {
            v.push((f[1].to_string(), nodes));
        }
    }
    v
}

pub fn parse(text: &str, want: &HashSet<String>) -> HashMap<String, OBody> {
    let mut out: HashMap<String, OBody> = HashMap::new();
    for l in text.lines() {
        let mut it = l.split('\t');
        let (Some(tag), Some(key)) = (it.next(), it.next()) else { continue };
        if tag == "body" {
            if want.contains(key) {
                let f: Vec<&str> = it.collect();
                let b = out.entry(key.to_string()).or_default();
                b.kind = f.first().unwrap_or(&"").trim_start_matches("kind=").to_string();
                b.nodes = f.get(1).map_or(0, |x| x.trim_start_matches("nodes=").parse().unwrap_or(0));
                b.errors = f.get(2) == Some(&"errors=true");
            }
            continue;
        }
        if tag == "capture" {
            let mut body = key;
            while !want.contains(body) {
                match body.rfind("::{closure#") {
                    Some(i) => body = &body[..i],
                    None => break,
                }
            }
            if want.contains(body) {
                let fields: HashMap<&str, &str> = it.filter_map(|f| f.split_once('=')).collect();
                let f = |n: &str| fields.get(n).unwrap_or(&"").to_string();
                let b = out.entry(body.to_string()).or_default();
                b.captures.entry(key.to_string()).or_default().push((f("place"), f("kind"), f("ty")));
            }
            continue;
        }
        let Some((body, span, mac)) = split_key(key) else { continue };
        if !want.contains(body) {
            continue;
        }
        // Records are sorted by tag, so `adjust` and `callee` lines come before the `body` line of their body.
        let b = out.entry(body.to_string()).or_default();
        let fields: HashMap<&str, &str> = it.filter_map(|f| f.split_once('=')).collect();
        match tag {
            "expr" | "pat" | "block" => {
                let t: &'static str = match tag {
                    "expr" => "expr",
                    "pat" => "pat",
                    _ => "block",
                };
                b.recs.entry(span).or_default().push(ORec {
                    kind: fields.get("kind").unwrap_or(&"").to_string(),
                    ty: strip_ctor(fields.get("ty").unwrap_or(&"")),
                    macro_made: mac,
                    tag: t,
                });
            }
            "callee" => b.callees.entry(span).or_default().push(OCallee {
                kind: fields.get("kind").unwrap_or(&"").to_string(),
                def: strip_ctor(fields.get("def").unwrap_or(&"")),
                args: fields.get("args").unwrap_or(&"-").to_string(),
            }),
            "closure" => {
                b.closures.insert(
                    fields.get("def").unwrap_or(&"").to_string(),
                    fields.get("kind").unwrap_or(&"").to_string(),
                );
            }
            "adjust" => b.adjusts.entry(span).or_default().push(fields.get("steps").unwrap_or(&"").to_string()),
            _ => {}
        }
    }
    out
}
