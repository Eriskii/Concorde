//! The dumps of `concorde-oracle --expansions` (`{core,alloc,std}/expansions.txt`): every item-position bang
//! expansion with its call span and its output tokens' text. Shared by concorde-expand's `tests/oracle_expansions.rs`
//! and concorde-front's `tests/oracle_expand.rs`.

use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct OExp {
    #[allow(dead_code)]
    pub id: u32,
    pub macro_: String,
    pub span: (String, u32, u32),
    pub invoker: u32,
    pub out_src: String,
    pub text: Option<String>,
}

pub fn norm_path(f: &str) -> String {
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
pub fn unescape(s: &str) -> String {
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

pub fn parse_span(s: &str) -> (String, u32, u32) {
    let s = s.split('^').next().unwrap();
    let (f, r) = s.rsplit_once(':').unwrap();
    let f = norm_path(f);
    let f = f.as_str();
    let (lo, hi) = r.split_once('-').unwrap();
    (f.to_string(), lo.parse().unwrap(), hi.parse().unwrap())
}

pub fn load_oracle(dir: &std::path::Path) -> HashMap<u32, OExp> {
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
