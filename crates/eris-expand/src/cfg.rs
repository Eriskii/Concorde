//! `cfg` predicates over tokens: `all(..)`, `any(..)`, `not(..)`, `name`, `name = "value"`, `true`, `false`.

use crate::tok::*;
use std::collections::HashSet;

/// The enabled configuration of one crate: entries are `name` or `name=value`.
#[derive(Clone, Default, Debug)]
pub struct CfgSet {
    pub set: HashSet<String>,
}

impl CfgSet {
    pub fn from_lines<'a>(it: impl IntoIterator<Item = &'a str>) -> CfgSet {
        let mut set = HashSet::new();
        for l in it {
            // `rustc --print cfg` writes `key="value"`; normalize to `key=value`.
            set.insert(l.trim().replace('"', ""));
        }
        CfgSet { set }
    }
    pub fn has(&self, name: &str) -> bool {
        self.set.contains(name)
    }
    pub fn has_kv(&self, k: &str, v: &str) -> bool {
        self.set.contains(&format!("{k}={v}"))
    }
}

pub struct CfgCx<'a> {
    pub t: &'a Toks,
    pub src: &'a Source,
    pub syms: &'a Symbols,
}

#[derive(Debug)]
pub struct CfgError(pub String);

impl CfgCx<'_> {
    fn text(&self, i: usize) -> String {
        String::from_utf8_lossy(self.syms.text(self.src, self.t.aux[i])).to_string()
    }

    /// Evaluates the predicate in tokens `lo..hi`.
    pub fn eval(&self, set: &CfgSet, lo: usize, hi: usize) -> Result<bool, CfgError> {
        if lo >= hi {
            return Err(CfgError("empty cfg predicate".into()));
        }
        let t = self.t;
        if t.kind[lo] != kind::IDENT {
            return Err(CfgError("cfg predicate must start with an identifier".into()));
        }
        let name = self.text(lo);
        if lo + 1 == hi {
            return Ok(match name.as_str() {
                "true" => true,
                "false" => false,
                _ => set.has(&name),
            });
        }
        if t.kind[lo + 1] == kind::OPEN_PAREN {
            let close = group_end(&t.view(), lo + 1, hi);
            let mut parts = vec![];
            let mut start = lo + 2;
            let mut i = lo + 2;
            while i < close {
                if kind::is_open(t.kind[i]) {
                    i = group_end(&t.view(), i, close) + 1;
                    continue;
                }
                if t.kind[i] == kind::PUNCT && t.aux[i] == b',' as u32 {
                    parts.push((start, i));
                    start = i + 1;
                }
                i += 1;
            }
            if start < close {
                parts.push((start, close));
            }
            return match name.as_str() {
                "all" => {
                    let mut r = true;
                    for (a, b) in parts {
                        r &= self.eval(set, a, b)?;
                    }
                    Ok(r)
                }
                "any" => {
                    let mut r = false;
                    for (a, b) in parts {
                        r |= self.eval(set, a, b)?;
                    }
                    Ok(r)
                }
                "not" if parts.len() == 1 => Ok(!self.eval(set, parts[0].0, parts[0].1)?),
                _ => Err(CfgError(format!("unknown cfg operator {name}"))),
            };
        }
        if hi == lo + 3
            && t.kind[lo + 1] == kind::PUNCT
            && t.aux[lo + 1] == b'=' as u32
            && t.kind[lo + 2] == kind::LIT_STR
        {
            let raw = self.src.text(t.lo[lo + 2], t.hi[lo + 2]);
            let v = String::from_utf8_lossy(&raw[1..raw.len() - 1]).to_string();
            return Ok(set.has_kv(&name, &v));
        }
        Err(CfgError(format!("malformed cfg predicate starting at {name}")))
    }
}
