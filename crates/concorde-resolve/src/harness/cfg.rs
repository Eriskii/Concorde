//! A small `#[cfg(..)]` evaluator over lexer tokens, for aarch64-apple-darwin and the std build. Test harness only:
//! `concorde-load` evaluates cfg for the real pipeline.

use std::collections::HashSet;

/// The cfg set of one crate.
#[derive(Clone, Debug)]
pub struct CfgSet {
    names: HashSet<String>,
    pairs: HashSet<(String, String)>,
}

impl CfgSet {
    /// aarch64-apple-darwin, release std build (no `test`, no `debug_assertions`), with the given crate features.
    pub fn darwin_aarch64(features: &[&str]) -> Self {
        let mut c = CfgSet { names: HashSet::new(), pairs: HashSet::new() };
        for n in ["unix", "target_thread_local", "panic_unwind", "reliable_f16", "reliable_f128"] {
            c.names.insert(n.to_string());
        }
        for (k, v) in [
            ("target_arch", "aarch64"),
            ("target_os", "macos"),
            ("target_family", "unix"),
            ("target_env", ""),
            ("target_vendor", "apple"),
            ("target_endian", "little"),
            ("target_pointer_width", "64"),
            ("target_abi", ""),
            ("panic", "unwind"),
            ("target_has_atomic", "8"),
            ("target_has_atomic", "16"),
            ("target_has_atomic", "32"),
            ("target_has_atomic", "64"),
            ("target_has_atomic", "ptr"),
            ("target_has_atomic_load_store", "8"),
            ("target_has_atomic_load_store", "16"),
            ("target_has_atomic_load_store", "32"),
            ("target_has_atomic_load_store", "64"),
            ("target_has_atomic_load_store", "ptr"),
            ("target_has_atomic_equal_alignment", "8"),
            ("target_has_atomic_equal_alignment", "16"),
            ("target_has_atomic_equal_alignment", "32"),
            ("target_has_atomic_equal_alignment", "64"),
            ("target_has_atomic_equal_alignment", "ptr"),
            ("target_feature", "neon"),
            ("target_feature", "fp-armv8"),
            ("target_feature", "aes"),
            ("target_feature", "sha2"),
            ("target_feature", "crc"),
            ("target_feature", "lse"),
            ("target_feature", "dotprod"),
            ("target_feature", "fp16"),
            ("target_feature", "rdm"),
            ("target_feature", "sha3"),
            ("target_feature", "rcpc"),
        ] {
            c.pairs.insert((k.to_string(), v.to_string()));
        }
        for f in features {
            c.pairs.insert(("feature".to_string(), f.to_string()));
        }
        c
    }

    pub fn add_name(&mut self, n: &str) {
        self.names.insert(n.to_string());
    }

    fn name(&self, n: &str) -> bool {
        self.names.contains(n)
    }

    fn pair(&self, k: &str, v: &str) -> bool {
        self.pairs.contains(&(k.to_string(), v.to_string()))
    }
}

/// Token access for the evaluator.
pub trait Toks {
    fn n(&self) -> usize;
    /// 0 = identifier (text returned), 1 = string literal (contents returned), 2 = punct `ch`, 3 = open paren,
    /// 4 = close paren, 5 = anything else.
    fn class(&self, i: usize) -> (u8, String);
}

/// Evaluates the predicate in tokens `[pos, ..)` (just after the opening parenthesis of `cfg(`); returns the value
/// and the position after the predicate.
pub fn eval_pred(t: &dyn Toks, mut pos: usize, cfg: &CfgSet) -> (bool, usize) {
    let (cls, text) = t.class(pos);
    if cls != 0 {
        return (true, pos + 1);
    }
    pos += 1;
    let next = if pos < t.n() { t.class(pos) } else { (5, String::new()) };
    match (text.as_str(), next.0) {
        ("all" | "any", 3) => {
            pos += 1;
            let (mut all, mut any) = (true, false);
            while pos < t.n() && t.class(pos).0 != 4 {
                let (v, p) = eval_pred(t, pos, cfg);
                all &= v;
                any |= v;
                pos = p;
                if pos < t.n() && t.class(pos) == (2, ",".into()) {
                    pos += 1;
                }
            }
            (if text == "all" { all } else { any }, pos + 1)
        }
        ("not", 3) => {
            let (v, p) = eval_pred(t, pos + 1, cfg);
            (!v, p + 1)
        }
        (_, 2) if next.1 == "=" => {
            let (c2, val) = t.class(pos + 1);
            let v = c2 == 1 && cfg.pair(&text, &val);
            (v, pos + 2)
        }
        _ => (cfg.name(&text), pos),
    }
}

/// Evaluates an attribute spanning tokens `[lo, hi)` (`# [ cfg ( pred ) ]`); `None` if it is not a `cfg`.
pub fn eval_cfg_attr(t: &dyn Toks, lo: usize, hi: usize, cfg: &CfgSet) -> Option<bool> {
    // `#` `!`? `[` `cfg` `(`
    let mut p = lo;
    if p < hi && t.class(p) == (2, "#".into()) {
        p += 1;
    }
    if p < hi && t.class(p) == (2, "!".into()) {
        p += 1;
    }
    p += 1; // `[`
    if p + 1 >= hi || t.class(p) != (0, "cfg".into()) || t.class(p + 1).0 != 3 {
        return None;
    }
    Some(eval_pred(t, p + 2, cfg).0)
}
