//! `cfg` predicates over tokens: `all(..)`, `any(..)`, `not(..)`, `name`, `name = "value"`, `true`, `false`.

use crate::tok::*;
use concorde_cpu::FxSet;

/// The enabled configuration of one crate: entries are `name` or `name=value`.
#[derive(Clone, Default, Debug)]
pub struct CfgSet {
    pub set: FxSet<String>,
}

impl CfgSet {
    pub fn from_lines<'a>(it: impl IntoIterator<Item = &'a str>) -> CfgSet {
        let iter = it.into_iter();
        let mut set = FxSet::with_capacity_and_hasher(iter.size_hint().0, Default::default());
        for l in iter {
            // `rustc --print cfg` writes `key="value"`; normalize to `key=value`.
            let t = l.trim();
            if t.contains('"') {
                set.insert(t.replace('"', ""));
            } else {
                set.insert(t.to_owned());
            }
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
    fn text(&self, i: usize) -> &str {
        std::str::from_utf8(self.syms.text(self.src, self.t.aux[i])).unwrap_or("")
    }

    /// The next comma-separated part of the predicate list `start..close`: `(lo, hi, start of the next part)`.
    fn part(&self, start: usize, close: usize) -> (usize, usize, usize) {
        let t = self.t;
        let mut i = start;
        while i < close {
            if kind::is_open(t.kind[i]) {
                i = group_end(&t.view(), i, close) + 1;
                continue;
            }
            if t.kind[i] == kind::PUNCT && t.aux[i] == b',' as u32 {
                return (start, i, i + 1);
            }
            i += 1;
        }
        (start, close, close)
    }

    /// Evaluates the predicate in tokens `lo..hi`.
    pub fn eval(&self, set: &CfgSet, mut lo: usize, mut hi: usize) -> Result<bool, CfgError> {
        let t = self.t;
        // An interpolated `$e:expr` keeps its invisible parentheses (`cfg_select! { $e => .. }`).
        while hi > lo + 1
            && t.kind[lo] == kind::OPEN_PAREN
            && t.flags[lo] & F_INVIS != 0
            && group_end(&t.view(), lo, hi) == hi - 1
        {
            lo += 1;
            hi -= 1;
        }
        if lo >= hi {
            return Err(CfgError("empty cfg predicate".into()));
        }
        if t.kind[lo] != kind::IDENT {
            return Err(CfgError("cfg predicate must start with an identifier".into()));
        }
        let name = self.text(lo);
        if lo + 1 == hi {
            return Ok(match name {
                "true" => true,
                "false" => false,
                _ => set.has(name),
            });
        }
        if t.kind[lo + 1] == kind::OPEN_PAREN {
            let close = group_end(&t.view(), lo + 1, hi);
            let mut start = lo + 2;
            return match name {
                "all" | "any" => {
                    let all = name == "all";
                    let mut r = all;
                    while start < close {
                        let (a, b, next) = self.part(start, close);
                        let v = self.eval(set, a, b)?;
                        if all {
                            r &= v;
                        } else {
                            r |= v;
                        }
                        start = next;
                    }
                    Ok(r)
                }
                "not" => {
                    let (a, b, next) = self.part(start, close);
                    if start >= close || next < close {
                        return Err(CfgError(format!("unknown cfg operator {name}")));
                    }
                    Ok(!self.eval(set, a, b)?)
                }
                // `version("1.50")` (`cfg_version`): the compiler's version (rustc's 1.99.1, or
                // `RUSTC_OVERRIDE_VERSION_STRING` as rustc reads it) is at least the given `major.minor[.patch]`.
                "version" if start + 1 == close && t.kind[start] == kind::LIT_STR => {
                    static OUR_VERSION: std::sync::OnceLock<Option<[u16; 3]>> = std::sync::OnceLock::new();
                    let cur = *OUR_VERSION.get_or_init(|| {
                        let ours = std::env::var("RUSTC_OVERRIDE_VERSION_STRING").unwrap_or_else(|_| "1.99.1".into());
                        parse_version(&ours)
                    });
                    let raw = self.src.text(t.lo[start], t.hi[start]);
                    let v = std::str::from_utf8(&raw[1..raw.len() - 1]).unwrap_or("");
                    Ok(match (parse_version(v), cur) {
                        (Some(min), Some(cur)) => cur >= min,
                        _ => false,
                    })
                }
                _ => Err(CfgError(format!("unknown cfg operator {name}"))),
            };
        }
        if hi == lo + 3
            && t.kind[lo + 1] == kind::PUNCT
            && t.aux[lo + 1] == b'=' as u32
            && matches!(t.kind[lo + 2], kind::LIT_STR | kind::LIT_RAW_STR)
        {
            let raw = self.src.text(t.lo[lo + 2], t.hi[lo + 2]);
            let owned;
            let v: &str = if t.kind[lo + 2] == kind::LIT_STR {
                std::str::from_utf8(&raw[1..raw.len() - 1]).unwrap_or("")
            } else {
                owned = crate::builtins::unquote(raw, t.kind[lo + 2]).unwrap_or_default();
                &owned
            };
            // `name=value` without allocating for the usual short ones.
            let mut buf = [0u8; 128];
            if name.len() + 1 + v.len() <= buf.len() {
                buf[..name.len()].copy_from_slice(name.as_bytes());
                buf[name.len()] = b'=';
                buf[name.len() + 1..name.len() + 1 + v.len()].copy_from_slice(v.as_bytes());
                let key = std::str::from_utf8(&buf[..name.len() + 1 + v.len()]).unwrap_or("");
                return Ok(set.has(key));
            }
            return Ok(set.has_kv(name, v));
        }
        Err(CfgError(format!("malformed cfg predicate starting at {name}")))
    }
}

/// `major.minor` or `major.minor.patch` (rustc's `parse_version`; a pre-release or other suffix is not a version).
fn parse_version(s: &str) -> Option<[u16; 3]> {
    let s = s.split(['-', ' ']).next()?;
    let mut it = s.split('.');
    let major = it.next()?.parse().ok()?;
    let minor = it.next()?.parse().ok()?;
    let patch = match it.next() {
        Some(p) => p.parse().ok()?,
        None => 0,
    };
    if it.next().is_some() {
        return None;
    }
    Some([major, minor, patch])
}

#[cfg(test)]
mod tests {
    use super::*;
    use concorde_lex::cpu::CpuLexer;

    fn eval_pred(pred: &str, cfgs: &[&str]) -> bool {
        let bytes = pred.as_bytes();
        let lex = CpuLexer::new(1).lex_blocking(bytes, &[0, bytes.len() as u32]).unwrap();
        let toks = Toks {
            kind: lex.kind().to_vec(),
            flags: lex.flags().to_vec(),
            lo: lex.lo().to_vec().into(),
            hi: lex.hi().to_vec().into(),
            aux: lex.aux().to_vec(),
            ctx: vec![0; lex.kind().len()],
        };
        let src = Source::new(bytes.to_vec());
        let syms = Symbols::new(lex.sym_lo().to_vec(), lex.sym_hi().to_vec());
        let set = CfgSet::from_lines(cfgs.iter().copied());
        let cx = CfgCx { t: &toks, src: &src, syms: &syms };
        cx.eval(&set, 0, toks.len()).expect("valid cfg predicate")
    }

    #[test]
    fn hashbrown_neon_and_sse2_target_feature_predicates() {
        let sse2_pred = r#"all(target_feature = "sse2", any(target_arch = "x86", target_arch = "x86_64"), not(miri),)"#;
        let neon_pred = r#"all(target_arch = "aarch64", target_feature = "neon", target_endian = "little", not(miri),)"#;
        let cfg_if_neon = format!("all(not({sse2_pred}), {neon_pred})");

        let arm64 = ["target_arch=aarch64", "target_endian=little", "target_feature=neon"];
        let x64 = ["target_arch=x86_64", "target_endian=little", "target_feature=sse2"];

        assert!(!eval_pred(sse2_pred, &arm64));
        assert!(eval_pred(neon_pred, &arm64));
        assert!(eval_pred(&cfg_if_neon, &arm64));

        assert!(eval_pred(sse2_pred, &x64));
        assert!(!eval_pred(neon_pred, &x64));
        assert!(!eval_pred(&cfg_if_neon, &x64));
    }
}
