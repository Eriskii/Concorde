//! cfg predicates read from source text, for the checks the rustc entry point makes before anything is loaded
//! (`rustc.rs`: a crate root's `#![feature]`, also behind `#![cfg_attr(pred, ..)]`).

use concorde_load::TargetSpec;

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

/// Evaluates cfg predicate `m` for `cfgs` on `target`: when `strict` is true, unrecognized forms return `None`
/// (for conservative static scanners); when false, they evaluate to `false`.
fn holds_eval(m: &Meta, cfgs: &[String], target: TargetSpec, depth: u32, strict: bool) -> Option<bool> {
    if depth > 32 {
        return (!strict).then_some(false);
    }
    let items = m.list.as_deref().unwrap_or(&[]);
    match (m.name.as_str(), &m.value, m.list.is_some()) {
        ("all", None, true) => {
            for x in items {
                if !holds_eval(x, cfgs, target, depth + 1, strict)? {
                    return Some(false);
                }
            }
            Some(true)
        }
        ("any", None, true) => {
            for x in items {
                if holds_eval(x, cfgs, target, depth + 1, strict)? {
                    return Some(true);
                }
            }
            Some(false)
        }
        ("not", None, true) => {
            if items.len() != 1 {
                return (!strict).then_some(false);
            }
            Some(!holds_eval(&items[0], cfgs, target, depth + 1, strict)?)
        }
        ("true", None, false) => Some(true),
        ("false", None, false) => Some(false),
        (_, _, true) => (!strict).then_some(false),
        (k, v, false) => {
            let want = match v {
                Some(v) => format!("{k}={v}"),
                None => k.to_string(),
            };
            Some(cfgs.contains(&want) || target.target_cfg().contains(&want.as_str()))
        }
    }
}

/// Whether `m` is an emitted `cfg(pred)` (or nested `cfg_attr(p, cfg(pred))`) whose predicate evaluates to `false`.
fn disables_cfg(m: &Meta, cfgs: &[String], target: TargetSpec, depth: u32) -> bool {
    if depth > 32 {
        return false;
    }
    match (m.name.as_str(), m.list.as_deref()) {
        ("cfg", Some([pred])) => holds_eval(pred, cfgs, target, 0, false) != Some(true),
        ("cfg_attr", Some([pred, attrs @ ..])) if holds_eval(pred, cfgs, target, 0, false) == Some(true) => {
            attrs.iter().any(|a| disables_cfg(a, cfgs, target, depth + 1))
        }
        _ => false,
    }
}

/// Whether the attribute `meta` enables a language feature: `feature(..)`, or `cfg_attr(pred, attrs..)` with a
/// predicate that holds and a `feature(..)` among its attributes (ignoring branches disabled by an emitted false `cfg`).
fn enables_feature(m: &Meta, cfgs: &[String], target: TargetSpec, depth: u32) -> bool {
    match (m.name.as_str(), m.list.as_deref()) {
        ("feature", Some(_)) => true,
        ("cfg_attr", Some([pred, attrs @ ..])) if depth < 32 && holds_eval(pred, cfgs, target, 0, false) == Some(true) => {
            if attrs.iter().any(|a| disables_cfg(a, cfgs, target, depth + 1)) {
                return false;
            }
            attrs.iter().any(|a| enables_feature(a, cfgs, target, depth + 1))
        }
        _ => false,
    }
}

/// Evaluates a `cfg(...)` predicate text `pred` strictly for a crate with `cfgs` on `target`; returns `None` if the
/// predicate cannot be parsed completely or uses an unrecognized form.
pub fn eval_cfg(pred: &str, cfgs: &[String], target: TargetSpec) -> Option<bool> {
    let mut p = Parser { t: lex(pred), i: 0 };
    let m = p.meta(0)?;
    if p.i != p.t.len() {
        return None;
    }
    holds_eval(&m, cfgs, target, 0, true)
}

/// Whether the inner attribute with text `attr` (inside `#![..]`) enables a feature for a crate with `cfgs` on `target`.
pub fn attr_enables_feature(attr: &str, cfgs: &[String], target: TargetSpec) -> bool {
    parse(attr).is_some_and(|m| enables_feature(&m, cfgs, target, 0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn features_through_cfg_attr() {
        let cfgs = vec!["feature=std".to_string(), "debug_assertions".to_string()];
        for (attr, want) in [
            ("feature(error_generic_member_access)", true),
            ("cfg_attr(docsrs, feature(doc_cfg))", false),
            ("cfg_attr(feature = \"std\", feature(x))", true),
            ("cfg_attr(all(unix, target_os = \"macos\"), allow(x), feature(y))", true),
            ("cfg_attr(not(debug_assertions), feature(y))", false),
            ("cfg_attr(any(), feature(y))", false),
            ("no_std", false),
            ("doc = \"feature(x)\"", false),
            ("cfg_attr(docsrs, doc(cfg(feature = \"x\")))", false),
            ("allow(clippy::feature)", false),
            // Non-ASCII / multi-byte UTF-8 punctuation (e.g. `⚠️` in `document-features`'s `#![doc = self_test!(...)]`).
            ("doc = \"⚠️\"", false),
            ("doc = self_test!(/** ## ⚠️ Can lead to explosions */)", false),
            ("cfg_attr(feature = \"std\", doc = \"🚀\", feature(x))", true),
            ("cfg_attr(all(), cfg(any()), feature(x))", false),
            ("cfg_attr(all(), cfg_attr(all(), cfg(any())), feature(x))", false),
            ("cfg_attr(all(), cfg(all()), feature(x))", true),
        ] {
            assert_eq!(attr_enables_feature(attr, &cfgs, TargetSpec::HOST), want, "attr={attr}");
        }
        assert!(attr_enables_feature(
            "cfg_attr(all(unix, target_os = \"linux\"), feature(y))",
            &cfgs,
            TargetSpec::AARCH64_UNKNOWN_LINUX_GNU,
        ));
        assert!(!attr_enables_feature(
            "cfg_attr(all(unix, target_os = \"macos\"), feature(y))",
            &cfgs,
            TargetSpec::AARCH64_UNKNOWN_LINUX_GNU,
        ));
        assert_eq!(eval_cfg("feature = \"std\"", &cfgs, TargetSpec::HOST), Some(true));
        assert_eq!(eval_cfg("all(unix, not(feature = \"missing\"))", &cfgs, TargetSpec::HOST), Some(true));
        assert_eq!(eval_cfg("any(windows, feature = \"missing\")", &cfgs, TargetSpec::HOST), Some(false));
        assert_eq!(eval_cfg("unknown_fn(a)", &cfgs, TargetSpec::HOST), None);
        assert_eq!(eval_cfg("feature = \"std\" trailing", &cfgs, TargetSpec::HOST), None);
        assert_eq!(
            eval_cfg(
                "all(target_arch = \"aarch64\", target_feature = \"neon\", target_endian = \"little\")",
                &cfgs,
                TargetSpec::HOST,
            ),
            Some(true),
        );
        assert_eq!(
            eval_cfg("all(target_arch = \"x86_64\", target_feature = \"sse2\")", &cfgs, TargetSpec::X86_64_UNKNOWN_LINUX_GNU),
            Some(true),
        );
        let extra = vec!["target_feature=avx2".to_string()];
        assert_eq!(eval_cfg("target_feature = \"avx2\"", &extra, TargetSpec::X86_64_UNKNOWN_LINUX_GNU), Some(true));
    }
}
