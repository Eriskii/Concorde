//! cfg predicates read from source text, for the checks the rustc entry point makes before anything is loaded
//! (`rustc.rs`: a crate root's `#![feature]`, also behind `#![cfg_attr(pred, ..)]`).

use concorde_load::cfgset::TARGET_CFG;

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Ident(String),
    Str(String),
    Punct(char),
}

fn lex(s: &str) -> Vec<Tok> {
    let mut v = vec![];
    let mut i = 0;
    while let Some(c) = s[i..].chars().next() {
        if c.is_whitespace() {
            i += c.len_utf8();
        } else if c == '"' {
            i += 1;
            let mut text = String::new();
            while let Some(ch) = s[i..].chars().next() {
                i += ch.len_utf8();
                if ch == '"' {
                    break;
                }
                if ch == '\\'
                    && let Some(esc) = s[i..].chars().next()
                {
                    text.push(esc);
                    i += esc.len_utf8();
                } else {
                    text.push(ch);
                }
            }
            v.push(Tok::Str(text));
        } else if c.is_alphanumeric() || c == '_' {
            let k = s[i..].find(|ch: char| !(ch.is_alphanumeric() || ch == '_')).map_or(s.len(), |k| i + k);
            v.push(Tok::Ident(s[i..k].to_string()));
            i = k;
        } else {
            v.push(Tok::Punct(c));
            i += c.len_utf8();
        }
    }
    v
}

/// A meta item: `name`, `name = "value"`, or `name(items, ..)`.
#[derive(Debug)]
struct Meta {
    name: String,
    value: Option<String>,
    list: Option<Vec<Meta>>,
}

struct Parser {
    t: Vec<Tok>,
    i: usize,
}

impl Parser {
    fn meta(&mut self, depth: u32) -> Option<Meta> {
        if depth > 32 {
            return None;
        }
        // Paths (`clippy::x`) are kept as their last segment.
        let mut name = match self.t.get(self.i)? {
            Tok::Ident(n) => n.clone(),
            _ => return None,
        };
        self.i += 1;
        while self.t.get(self.i) == Some(&Tok::Punct(':')) && self.t.get(self.i + 1) == Some(&Tok::Punct(':')) {
            if let Some(Tok::Ident(n)) = self.t.get(self.i + 2) {
                name = n.clone();
            }
            self.i += 3;
        }
        match self.t.get(self.i) {
            Some(Tok::Punct('=')) => {
                self.i += 1;
                let value = match self.t.get(self.i) {
                    Some(Tok::Str(s)) | Some(Tok::Ident(s)) => s.clone(),
                    _ => String::new(),
                };
                self.i += 1;
                Some(Meta { name, value: Some(value), list: None })
            }
            Some(Tok::Punct('(')) => {
                self.i += 1;
                let mut items = vec![];
                while self.i < self.t.len() && self.t[self.i] != Tok::Punct(')') {
                    match self.meta(depth + 1) {
                        Some(m) => items.push(m),
                        None => self.skip_item(),
                    }
                    if self.t.get(self.i) == Some(&Tok::Punct(',')) {
                        self.i += 1;
                    }
                }
                self.i += 1;
                Some(Meta { name, value: None, list: Some(items) })
            }
            _ => Some(Meta { name, value: None, list: None }),
        }
    }

    /// Past an item this parser does not read (a literal, a token tree), to the next `,` or `)` at its depth.
    fn skip_item(&mut self) {
        let mut depth = 0i32;
        while let Some(t) = self.t.get(self.i) {
            match t {
                Tok::Punct('(') | Tok::Punct('[') | Tok::Punct('{') => depth += 1,
                Tok::Punct(')') | Tok::Punct(']') | Tok::Punct('}') if depth == 0 => return,
                Tok::Punct(')') | Tok::Punct(']') | Tok::Punct('}') => depth -= 1,
                Tok::Punct(',') if depth == 0 => return,
                _ => {}
            }
            self.i += 1;
        }
    }
}

fn parse(s: &str) -> Option<Meta> {
    Parser { t: lex(s), i: 0 }.meta(0)
}

/// Whether the cfg predicate `m` holds for a crate with `cfgs` (`key` / `key=value`) on this target.
fn holds(m: &Meta, cfgs: &[String], depth: u32) -> bool {
    if depth > 32 {
        return false;
    }
    let items = m.list.as_deref().unwrap_or(&[]);
    match (m.name.as_str(), &m.value, m.list.is_some()) {
        ("all", None, true) => items.iter().all(|x| holds(x, cfgs, depth + 1)),
        ("any", None, true) => items.iter().any(|x| holds(x, cfgs, depth + 1)),
        ("not", None, true) => items.len() == 1 && !holds(&items[0], cfgs, depth + 1),
        ("true", None, false) => true,
        ("false", None, false) => false,
        (_, _, true) => false,
        (k, v, false) => {
            let want = match v {
                Some(v) => format!("{k}={v}"),
                None => k.to_string(),
            };
            cfgs.contains(&want) || TARGET_CFG.contains(&want.as_str())
        }
    }
}

/// Whether the attribute `meta` enables a language feature: `feature(..)`, or `cfg_attr(pred, attrs..)` with a
/// predicate that holds and a `feature(..)` among its attributes.
fn enables_feature(m: &Meta, cfgs: &[String], depth: u32) -> bool {
    match (m.name.as_str(), m.list.as_deref()) {
        ("feature", Some(_)) => true,
        ("cfg_attr", Some([pred, attrs @ ..])) if depth < 32 && holds(pred, cfgs, 0) => {
            attrs.iter().any(|a| enables_feature(a, cfgs, depth + 1))
        }
        _ => false,
    }
}

/// Whether the inner attribute with text `attr` (inside `#![..]`) enables a feature for a crate with `cfgs`.
pub fn attr_enables_feature(attr: &str, cfgs: &[String]) -> bool {
    parse(attr).is_some_and(|m| enables_feature(&m, cfgs, 0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn features_through_cfg_attr() {
        let cfgs = vec!["feature=std".to_string(), "debug_assertions".to_string()];
        assert!(attr_enables_feature("feature(error_generic_member_access)", &cfgs));
        assert!(!attr_enables_feature("cfg_attr(docsrs, feature(doc_cfg))", &cfgs));
        assert!(attr_enables_feature("cfg_attr(feature = \"std\", feature(x))", &cfgs));
        assert!(attr_enables_feature("cfg_attr(all(unix, target_os = \"macos\"), allow(x), feature(y))", &cfgs));
        assert!(!attr_enables_feature("cfg_attr(not(debug_assertions), feature(y))", &cfgs));
        assert!(!attr_enables_feature("cfg_attr(any(), feature(y))", &cfgs));
        assert!(!attr_enables_feature("no_std", &cfgs));
        assert!(!attr_enables_feature("doc = \"feature(x)\"", &cfgs));
        assert!(!attr_enables_feature("cfg_attr(docsrs, doc(cfg(feature = \"x\")))", &cfgs));
        assert!(!attr_enables_feature("allow(clippy::feature)", &cfgs));
        // Non-ASCII / multi-byte UTF-8 punctuation (e.g. `⚠️` in `document-features`'s `#![doc = self_test!(...)]`).
        assert!(!attr_enables_feature("doc = \"⚠️\"", &cfgs));
        assert!(!attr_enables_feature("doc = self_test!(/** ## ⚠️ Can lead to explosions */)", &cfgs));
        assert!(attr_enables_feature("cfg_attr(feature = \"std\", doc = \"🚀\", feature(x))", &cfgs));
    }
}
