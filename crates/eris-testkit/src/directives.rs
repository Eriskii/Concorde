//! compiletest header parsing, following `src/tools/compiletest` at tag 1.99.1.
//!
//! A directive line is `//@ name: value`, `//@ name remark`, or `//@[rev] name...` for one revision.

#[derive(Clone, Debug, PartialEq)]
pub struct Directive {
    pub revision: Option<String>,
    pub name: String,
    /// Text after `name:` when the colon form is used.
    pub value: Option<String>,
    /// Text after `name ` when the space form is used (usually a remark).
    pub remark: Option<String>,
    pub line: usize,
}

impl Directive {
    pub fn applies_to(&self, revision: Option<&str>) -> bool {
        self.revision.is_none() || self.revision.as_deref() == revision
    }

    pub fn value_trimmed(&self) -> &str {
        self.value.as_deref().unwrap_or("").trim()
    }
}

/// Every `//@` line of a test file, in order (the whole file is scanned, as compiletest does).
pub fn scan(src: &str) -> Vec<Directive> {
    let mut out = vec![];
    for (i, line) in src.lines().enumerate() {
        let Some(after) = line.trim().strip_prefix("//@") else { continue };
        let after = after.trim_start();
        let (revision, raw) = match after.strip_prefix('[') {
            Some(rest) => match rest.split_once(']') {
                Some((rev, raw)) => (Some(rev.to_string()), raw.trim_start()),
                None => continue,
            },
            None => (None, after),
        };
        let name_end = raw.find([':', ' ']).unwrap_or(raw.len());
        let name = &raw[..name_end];
        if name.is_empty() {
            continue;
        }
        let rest = raw.get(name_end + 1..).map(str::to_string);
        let (value, remark) = match raw.as_bytes().get(name_end) {
            Some(b':') => (rest, None),
            Some(b' ') => (None, rest),
            _ => (None, None),
        };
        out.push(Directive { revision, name: name.to_string(), value, remark, line: i + 1 });
    }
    out
}

/// compiletest's `split_flags`: whitespace separated, single quotes keep a flag together.
pub fn split_flags(flags: &str) -> Vec<String> {
    flags
        .split('\'')
        .enumerate()
        .flat_map(|(i, f)| if i % 2 == 1 { vec![f] } else { f.split_whitespace().collect() })
        .map(str::to_string)
        .collect()
}

/// The edition a test is run with (`//@ edition: 2021`, `2018..2024`, `2021..`): the lower bound.
pub fn edition_of(value: &str) -> String {
    let v = value.trim();
    v.split("..").next().unwrap_or(v).trim().to_string()
}

pub fn parse_env(nv: &str) -> (String, String) {
    let (k, v) = nv.split_once('=').unwrap_or((nv, ""));
    (k.trim().to_string(), v.to_string())
}

#[derive(Clone, Debug, PartialEq)]
pub struct Annotation {
    /// Line the diagnostic is expected on; 0 for `//~?` (no line).
    pub line: usize,
    pub kind: String,
    pub msg: String,
}

/// Expected-diagnostic annotations (`//~ ERROR msg`, `//~^`, `//~|`, `//~v`, `//[rev]~`) for one revision.
pub fn annotations(src: &str, revision: Option<&str>) -> Vec<Annotation> {
    let mut out = vec![];
    let mut last_nonfollow: Option<usize> = None;
    for (i, line) in src.lines().enumerate() {
        let line_num = i + 1;
        let Some((revs, adjust, rest)) = find_tilde(line) else { continue };
        match (revision, &revs) {
            (Some(r), Some(list)) if !list.split(',').any(|x| x == r) => continue,
            (None, Some(_)) => continue,
            _ => {}
        }
        let rest = rest.trim_start();
        let kind_end = rest.find(|c: char| c != '_' && !c.is_ascii_alphabetic()).unwrap_or(rest.len());
        let kind_str = &rest[..kind_end];
        let (kind, untrimmed) = match kind_str {
            "HELP" | "help" => ("HELP", &rest[kind_end..]),
            "ERROR" | "error" => ("ERROR", &rest[kind_end..]),
            "NOTE" | "note" => ("NOTE", &rest[kind_end..]),
            "SUGGESTION" => ("SUGGESTION", &rest[kind_end..]),
            "WARN" | "WARNING" | "warn" | "warning" => ("WARN", &rest[kind_end..]),
            "RAW" => ("RAW", &rest[kind_end..]),
            _ => ("UNKNOWN", rest),
        };
        let msg = untrimmed.strip_prefix(':').unwrap_or(untrimmed).trim().to_string();
        let (follow, target) = match adjust {
            "|" => (true, last_nonfollow.unwrap_or(0)),
            "?" => (false, 0),
            a if a.starts_with('v') => (false, line_num + a.len()),
            a => (false, line_num.saturating_sub(a.len())),
        };
        if !follow {
            last_nonfollow = Some(target);
        }
        out.push(Annotation { line: target, kind: kind.to_string(), msg });
    }
    out
}

/// Finds `//(\[revs\])?~(\?|\||[v^]*)` in a line: returns (revs, adjust, text after the sigil).
fn find_tilde(line: &str) -> Option<(Option<String>, &str, &str)> {
    let mut from = 0;
    while let Some(pos) = line[from..].find("//") {
        let start = from + pos + 2;
        from = start;
        let mut rest = &line[start..];
        let mut revs = None;
        if let Some(r) = rest.strip_prefix('[') {
            let Some((list, after)) = r.split_once(']') else { continue };
            if list.is_empty() || !list.chars().all(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | ',')) {
                continue;
            }
            revs = Some(list.to_string());
            rest = after;
        }
        let Some(rest) = rest.strip_prefix('~') else { continue };
        let adj_len = match rest.as_bytes().first() {
            Some(b'?') | Some(b'|') => 1,
            _ => rest.bytes().take_while(|b| *b == b'v' || *b == b'^').count(),
        };
        return Some((revs, &rest[..adj_len], &rest[adj_len..]));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scans_directives() {
        let d = scan(
            "//@ run-pass\n  //@[a] compile-flags: -O 'x y'\n//@ ignore-windows -- reason\nfn main(){}\n// @ nope\n",
        );
        assert_eq!(d.len(), 3);
        assert_eq!(d[0].name, "run-pass");
        assert_eq!(d[1].revision.as_deref(), Some("a"));
        assert_eq!(split_flags(d[1].value_trimmed()), vec!["-O", "x y"]);
        assert_eq!(d[2].remark.as_deref(), Some("-- reason"));
    }

    #[test]
    fn parses_annotations() {
        let src = "fn f() {\n  x; //~ ERROR first\n  //~^ NOTE up\n  //~| ERROR same line\n  //~v WARN below\n  y;\n  z; //[a]~ ERROR only a\n}\n";
        let a = annotations(src, None);
        assert_eq!(a.len(), 4);
        assert_eq!((a[0].line, a[0].kind.as_str(), a[0].msg.as_str()), (2, "ERROR", "first"));
        assert_eq!(a[1].line, 2);
        assert_eq!(a[2].line, 2);
        assert_eq!((a[3].line, a[3].kind.as_str()), (6, "WARN"));
        let b = annotations(src, Some("a"));
        assert_eq!(b.len(), 5);
    }

    #[test]
    fn edition_ranges() {
        assert_eq!(edition_of("2021"), "2021");
        assert_eq!(edition_of("2018..2024"), "2018");
        assert_eq!(edition_of("2021.."), "2021");
    }
}
