//! A small `#[cfg(..)]` evaluator over lexer tokens, for aarch64-apple-darwin and the std build. Test harness only:
//! `concorde-load` evaluates cfg for the real pipeline.

use concorde_cpu::FxSet;

/// The cfg set of one crate.
#[derive(Clone, Debug)]
pub struct CfgSet {
    names: FxSet<String>,
    pairs: FxSet<(String, String)>,
}

impl CfgSet {
    /// aarch64-apple-darwin, release std build (no `test`, no `debug_assertions`), with the given crate features.
    pub fn darwin_aarch64(features: &[&str]) -> Self {
        let mut c = CfgSet { names: FxSet::default(), pairs: FxSet::default() };
        for n in ["unix", "target_thread_local", "panic_unwind", "reliable_f16", "reliable_f128"] {
            c.names.insert(n.to_string());
        }
        for (k, v) in [
            ("target_arch", "aarch64"), ("target_os", "macos"), ("target_family", "unix"), ("target_env", ""),
            ("target_vendor", "apple"), ("target_endian", "little"), ("target_pointer_width", "64"),
            ("target_abi", ""), ("panic", "unwind"),
        ] {
            c.pairs.insert((k.to_string(), v.to_string()));
        }
        for k in ["target_has_atomic", "target_has_atomic_load_store", "target_has_atomic_equal_alignment"] {
            for w in ["8", "16", "32", "64", "ptr"] {
                c.pairs.insert((k.to_string(), w.to_string()));
            }
        }
        for f in ["neon", "fp-armv8", "aes", "sha2", "crc", "lse", "dotprod", "fp16", "rdm", "sha3", "rcpc"] {
            c.pairs.insert(("target_feature".to_string(), f.to_string()));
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

/// Evaluates an attribute spanning tokens `[lo, hi)` (`#[cfg(pred)]` or `#[cfg_attr(pred, ...)]` emitting `cfg(...)`);
/// `None` if it carries no active `cfg`.
pub fn eval_cfg_attr(t: &dyn Toks, lo: usize, hi: usize, cfg: &CfgSet) -> Option<bool> {
    // `#` `!`? `[` content `]`
    let mut p = lo;
    if p < hi && t.class(p) == (2, "#".into()) {
        p += 1;
    }
    if p < hi && t.class(p) == (2, "!".into()) {
        p += 1;
    }
    p += 1; // `[`
    let end = hi.saturating_sub(1);
    eval_cfg_content(t, p, end, cfg)
}

fn skip_group(t: &dyn Toks, open: usize, hi: usize) -> usize {
    let mut depth = 0usize;
    let mut i = open;
    while i < hi {
        match t.class(i).0 {
            3 => depth += 1,
            4 => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return i;
                }
            }
            _ => {}
        }
        i += 1;
    }
    hi
}

fn eval_cfg_content(t: &dyn Toks, lo: usize, hi: usize, cfg: &CfgSet) -> Option<bool> {
    if lo + 1 >= hi || t.class(lo + 1).0 != 3 {
        return None;
    }
    let head = t.class(lo);
    if head == (0, "cfg".into()) {
        return Some(eval_pred(t, lo + 2, cfg).0);
    }
    if head != (0, "cfg_attr".into()) {
        return None;
    }
    let close = skip_group(t, lo + 1, hi);
    if close >= hi {
        return None;
    }
    let (a, b) = (lo + 2, close);
    let mut parts = Vec::new();
    let (mut start, mut i) = (a, a);
    while i < b {
        let c = t.class(i);
        if c.0 == 3 {
            i = skip_group(t, i, b) + 1;
            continue;
        }
        if c == (2, ",".into()) {
            if i > start {
                parts.push((start, i));
            }
            start = i + 1;
        }
        i += 1;
    }
    if start < b {
        parts.push((start, b));
    }
    let &(p0, _) = parts.first()?;
    if !eval_pred(t, p0, cfg).0 {
        return None;
    }
    let mut any = false;
    for &(x, y) in &parts[1..] {
        if let Some(v) = eval_cfg_content(t, x, y, cfg) {
            any = true;
            if !v {
                return Some(false);
            }
        }
    }
    any.then_some(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestToks(Vec<(u8, &'static str)>);
    impl Toks for TestToks {
        fn n(&self) -> usize {
            self.0.len()
        }
        fn class(&self, i: usize) -> (u8, String) {
            let (c, s) = self.0[i];
            (c, s.to_string())
        }
    }

    #[test]
    fn eval_cfg_attr_handles_cfg_attr_emitting_cfg() {
        let cfg = CfgSet::darwin_aarch64(&[]);
        // `#[cfg_attr(all(), cfg(any()))]` -> Some(false)
        let t1 = TestToks(vec![
            (2, "#"), (3, "["), (0, "cfg_attr"), (3, "("),
            (0, "all"), (3, "("), (4, ")"), (2, ","),
            (0, "cfg"), (3, "("), (0, "any"), (3, "("), (4, ")"), (4, ")"),
            (4, ")"), (4, "]"),
        ]);
        assert_eq!(eval_cfg_attr(&t1, 0, t1.n(), &cfg), Some(false));
        // `#[cfg_attr(all(), allow(x), cfg_attr(all(), cfg(any())))]` -> Some(false)
        let t2 = TestToks(vec![
            (2, "#"), (3, "["), (0, "cfg_attr"), (3, "("),
            (0, "all"), (3, "("), (4, ")"), (2, ","),
            (0, "allow"), (3, "("), (0, "x"), (4, ")"), (2, ","),
            (0, "cfg_attr"), (3, "("), (0, "all"), (3, "("), (4, ")"), (2, ","),
            (0, "cfg"), (3, "("), (0, "any"), (3, "("), (4, ")"), (4, ")"), (4, ")"),
            (4, ")"), (4, "]"),
        ]);
        assert_eq!(eval_cfg_attr(&t2, 0, t2.n(), &cfg), Some(false));
        // `#[cfg_attr(any(), cfg(any()))]` -> None (outer pred false)
        let t3 = TestToks(vec![
            (2, "#"), (3, "["), (0, "cfg_attr"), (3, "("),
            (0, "any"), (3, "("), (4, ")"), (2, ","),
            (0, "cfg"), (3, "("), (0, "any"), (3, "("), (4, ")"), (4, ")"),
            (4, ")"), (4, "]"),
        ]);
        assert_eq!(eval_cfg_attr(&t3, 0, t3.n(), &cfg), None);
        // `#[cfg_attr(all(), cfg(all()))]` -> Some(true)
        let t4 = TestToks(vec![
            (2, "#"), (3, "["), (0, "cfg_attr"), (3, "("),
            (0, "all"), (3, "("), (4, ")"), (2, ","),
            (0, "cfg"), (3, "("), (0, "all"), (3, "("), (4, ")"), (4, ")"),
            (4, ")"), (4, "]"),
        ]);
        assert_eq!(eval_cfg_attr(&t4, 0, t4.n(), &cfg), Some(true));
    }
}
