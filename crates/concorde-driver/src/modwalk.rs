//! The source files of a crate as its `mod name;` items name them, read as text before anything is loaded: where the
//! library search (`libs.rs`) looks for `extern crate` items beyond the root file. Files are found as rustc finds them
//! (`#[path = ".."]`, `name.rs`, `name/mod.rs`, inline modules' directories), but cfgs are not evaluated, so a file a
//! false cfg removes is read too (at worst a library the program does not use is loaded).

use std::path::{Path, PathBuf};

/// At most this many files per crate.
const MAX_FILES: usize = 4096;

/// A word, a string literal's contents, or a punctuation character, from Rust source with its comments dropped.
#[derive(Debug, PartialEq)]
enum Tok<'a> {
    Word(&'a str),
    Str(&'a str),
    Punct(u8),
}

fn tokens(src: &str) -> Vec<Tok<'_>> {
    let b = src.as_bytes();
    let mut v = vec![];
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
        } else if b[i..].starts_with(b"//") {
            i = src[i..].find('\n').map_or(b.len(), |k| i + k);
        } else if b[i..].starts_with(b"/*") {
            let mut depth = 0usize;
            while i < b.len() {
                if b[i..].starts_with(b"/*") {
                    depth += 1;
                    i += 2;
                } else if b[i..].starts_with(b"*/") {
                    depth -= 1;
                    i += 2;
                    if depth == 0 {
                        break;
                    }
                } else {
                    i += 1;
                }
            }
        } else if (c == b'r' || c == b'b') && raw_str_start(b, i).is_some() {
            let (hashes, body) = raw_str_start(b, i).unwrap_or((0, i));
            let close: Vec<u8> = std::iter::once(b'"').chain(std::iter::repeat_n(b'#', hashes)).collect();
            let end = b[body..].windows(close.len()).position(|w| w == close.as_slice()).map_or(b.len(), |k| body + k);
            v.push(Tok::Str(&src[body..end]));
            i = (end + close.len()).min(b.len());
        } else if c == b'"' {
            let mut k = i + 1;
            while k < b.len() && b[k] != b'"' {
                k += if b[k] == b'\\' { 2 } else { 1 };
            }
            v.push(Tok::Str(&src[i + 1..k.min(b.len())]));
            i = k + 1;
        } else if c == b'\'' {
            // A char literal (`'x'`, `'\n'`, `'"'`) or a lifetime (`'a`): only the former is skipped as a unit.
            let close = if b.get(i + 1) == Some(&b'\\') { b[i + 2..].iter().position(|&x| x == b'\'') } else { None };
            // The character after the quote, by its UTF-8 length (`'é'` is four bytes).
            let n = src[i + 1..].chars().next().map_or(1, char::len_utf8);
            i = match close {
                Some(k) => i + 3 + k,
                None if b.get(i + 1 + n) == Some(&b'\'') => i + 2 + n,
                None => i + 1,
            };
        } else if c.is_ascii_alphanumeric() || c == b'_' || c >= 0x80 {
            let k = src[i..].find(|ch: char| !(ch.is_alphanumeric() || ch == '_')).map_or(src.len(), |k| i + k);
            if k > i {
                v.push(Tok::Word(&src[i..k]));
                i = k;
            } else {
                // A non-ASCII character outside words (a BOM, an emoji, `\u{85}`): skipped whole, so `i` stays on a
                // character boundary (one byte in, `src[i..]` panicked).
                i += src[i..].chars().next().map_or(1, char::len_utf8);
            }
        } else {
            v.push(Tok::Punct(c));
            i += 1;
        }
    }
    v
}

/// At `i`, `r"`, `r#"`, `br"`, ...: the number of `#`s and where the contents start.
fn raw_str_start(b: &[u8], i: usize) -> Option<(usize, usize)> {
    let mut k = i;
    if b[k] == b'b' {
        k += 1;
    }
    if b.get(k) != Some(&b'r') || (i > 0 && (b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_')) {
        return None;
    }
    k += 1;
    let hashes = b[k..].iter().take_while(|&&x| x == b'#').count();
    (b.get(k + hashes) == Some(&b'"')).then_some((hashes, k + hashes + 1))
}

/// Whether the attribute tokens starting after `#[` are `cfg(test)` or `cfg(all(..., test, ...))`.
fn is_cfg_test_attr(t: &[Tok<'_>], at: usize) -> bool {
    if t.get(at) != Some(&Tok::Word("cfg")) || t.get(at + 1) != Some(&Tok::Punct(b'(')) {
        return false;
    }
    if t.get(at + 2) == Some(&Tok::Word("test")) && t.get(at + 3) == Some(&Tok::Punct(b')')) {
        return true;
    }
    if t.get(at + 2) == Some(&Tok::Word("all")) && t.get(at + 3) == Some(&Tok::Punct(b'(')) {
        let mut depth = 1usize;
        let mut k = at + 4;
        while k < t.len() && depth > 0 {
            match &t[k] {
                Tok::Punct(b'(') => depth += 1,
                Tok::Punct(b')') => depth -= 1,
                Tok::Word("test") if depth == 1 => return true,
                _ => {}
            }
            k += 1;
        }
    }
    false
}

/// The files the `mod name;` items of a file with text `src` name (`dir`: where its own module's children live), each
/// with the directory of its children. When `include_tests` is false, `#[cfg(test)]` modules are skipped.
fn children(dir: &Path, src: &str, include_tests: bool) -> Vec<(PathBuf, PathBuf)> {
    let t = tokens(src);
    let mut out = vec![];
    // The directories of the inline modules around the current token, and the brace depth each was opened at.
    let mut inline: Vec<(PathBuf, usize)> = vec![];
    let mut depth = 0usize;
    let mut path_attr: Option<&str> = None;
    let mut cfg_test = false;
    let mut i = 0;
    while i < t.len() {
        match &t[i] {
            Tok::Punct(b'{') => depth += 1,
            Tok::Punct(b'}') => {
                depth = depth.saturating_sub(1);
                if inline.last().is_some_and(|x| x.1 == depth) {
                    inline.pop();
                }
                path_attr = None;
                cfg_test = false;
            }
            // `#[path = "x.rs"]` and `#[cfg(test)]` apply to the `mod` item they precede.
            Tok::Punct(b'#') if t.get(i + 1) == Some(&Tok::Punct(b'[')) => {
                if let (Some(Tok::Word("path")), Some(Tok::Punct(b'=')), Some(Tok::Str(p))) =
                    (t.get(i + 2), t.get(i + 3), t.get(i + 4))
                {
                    path_attr = Some(p);
                } else if is_cfg_test_attr(&t, i + 2) {
                    cfg_test = true;
                }
            }
            Tok::Word("mod") => {
                if let Some(Tok::Word(name)) = t.get(i + 1) {
                    if cfg_test && !include_tests {
                        if t.get(i + 2) == Some(&Tok::Punct(b'{')) {
                            // Skip the entire `#[cfg(test)] mod name { ... }` body.
                            let mut d = 1usize;
                            i += 3;
                            while i < t.len() && d > 0 {
                                match &t[i] {
                                    Tok::Punct(b'{') => d += 1,
                                    Tok::Punct(b'}') => d -= 1,
                                    _ => {}
                                }
                                i += 1;
                            }
                            path_attr = None;
                            cfg_test = false;
                            continue;
                        }
                        path_attr = None;
                        cfg_test = false;
                        i += 1;
                        continue;
                    }
                    let name = name.strip_prefix("r#").unwrap_or(name);
                    let here = inline.last().map_or(dir, |x| x.0.as_path());
                    match t.get(i + 2) {
                        Some(Tok::Punct(b';')) => {
                            let found = match path_attr {
                                Some(p) => Some(here.join(p)).filter(|f| f.is_file()),
                                None => [here.join(format!("{name}.rs")), here.join(name).join("mod.rs")]
                                    .into_iter()
                                    .find(|p| p.is_file()),
                            };
                            if let Some(f) = found {
                                // A file module's children live in `name/` next to it, unless it is a `mod.rs` or
                                // named by `#[path]` (then next to it).
                                let stem_dir = if path_attr.is_some() || f.file_name().is_some_and(|n| n == "mod.rs") {
                                    f.parent().unwrap_or(here).to_path_buf()
                                } else {
                                    here.join(name)
                                };
                                out.push((f, stem_dir));
                            }
                        }
                        Some(Tok::Punct(b'{')) => {
                            let d = match path_attr {
                                Some(p) => here.join(p),
                                None => here.join(name),
                            };
                            inline.push((d, depth));
                            depth += 1;
                            i += 2;
                        }
                        _ => {}
                    }
                }
                path_attr = None;
                cfg_test = false;
            }
            Tok::Punct(b';') => {
                path_attr = None;
                cfg_test = false;
            }
            _ => {}
        }
        i += 1;
    }
    out
}

/// The crate's files from its root `root`: the root first, then its modules' files (including `#[cfg(test)]` modules),
/// skipping any missing non-root module files gracefully.
pub fn crate_files(root: &Path) -> Vec<(PathBuf, String)> {
    crate_files_filtered(root, true)
}

/// Like `crate_files`, optionally skipping `#[cfg(test)]` modules when `include_tests` is false (non-`--test` lib
/// manifests / dep-info). Missing non-root module files are skipped gracefully without failing.
pub fn crate_files_filtered(root: &Path, include_tests: bool) -> Vec<(PathBuf, String)> {
    let Ok(src) = std::fs::read_to_string(root) else { return vec![] };
    let dir = root.parent().unwrap_or(Path::new(".")).to_path_buf();
    let mut out = vec![(root.to_path_buf(), src)];
    let mut queue = vec![(0usize, dir)];
    let mut seen: concorde_cpu::FxSet<PathBuf> = concorde_cpu::FxSet::default();
    seen.insert(root.to_path_buf());
    while let Some((idx, dir)) = queue.pop() {
        let next = children(&dir, &out[idx].1, include_tests);
        for (f, d) in next {
            if out.len() >= MAX_FILES || !seen.insert(f.clone()) {
                continue;
            }
            if let Ok(s) = std::fs::read_to_string(&f) {
                let i = out.len();
                out.push((f, s));
                queue.push((i, d));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_ascii_outside_words() {
        let t = tokens("\u{feff}fn main() { let s = \"a😃b\"; /* 🤔 */ x\u{85}y; 'é'; ünï_1 }");
        let words: Vec<&str> = t.iter().filter_map(|t| if let Tok::Word(w) = t { Some(*w) } else { None }).collect();
        assert_eq!(words, ["fn", "main", "let", "s", "x", "y", "ünï_1"]);
    }

    #[test]
    fn finds_module_files() {
        let d = std::env::temp_dir().join(format!("concorde-modwalk-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("a/b")).unwrap();
        std::fs::create_dir_all(d.join("c")).unwrap();
        std::fs::create_dir_all(d.join("inl/deep")).unwrap();
        let w = |p: &str, s: &str| std::fs::write(d.join(p), s).unwrap();
        w(
            "lib.rs",
            "// mod commented;\nmod a; #[cfg(x)] mod c;\n#[path = \"other.rs\"] mod renamed;\n\
             mod inl { mod deep; }\nconst S: &str = \"mod fake;\"; fn f() { let r = r#\"mod raw;\"#; }",
        );
        w("a.rs", "pub mod b; extern crate one;");
        w("a/b.rs", "extern crate two;");
        w("c/mod.rs", "mod d;");
        w("c/d.rs", "");
        w("other.rs", "");
        w("inl/deep.rs", "");
        let files: Vec<String> = crate_files(&d.join("lib.rs"))
            .iter()
            .map(|f| f.0.strip_prefix(&d).unwrap().to_string_lossy().into_owned())
            .collect();
        let mut sorted = files.clone();
        sorted.sort();
        assert_eq!(sorted, ["a.rs", "a/b.rs", "c/d.rs", "c/mod.rs", "inl/deep.rs", "lib.rs", "other.rs"], "{files:?}");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn skips_cfg_test_and_missing_modules() {
        let d = std::env::temp_dir().join(format!("concorde-modwalk-cfgtest-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("tests")).unwrap();
        std::fs::write(
            d.join("lib.rs"),
            "mod real;\n#[cfg(test)]\nmod missing_tests;\n#[cfg(test)]\nmod tests;\n\
             #[cfg(all(test, feature = \"std\"))]\nmod inline_t { mod sub; }\n\
             #[path = \"does_not_exist.rs\"]\n#[cfg(windows)]\nmod win;\n",
        )
        .unwrap();
        std::fs::write(d.join("real.rs"), "").unwrap();
        std::fs::write(d.join("tests/mod.rs"), "").unwrap();
        let mut no_test: Vec<String> = crate_files_filtered(&d.join("lib.rs"), false)
            .iter()
            .map(|f| f.0.strip_prefix(&d).unwrap().to_string_lossy().into_owned())
            .collect();
        no_test.sort();
        assert_eq!(no_test, ["lib.rs", "real.rs"]);
        let mut with_test: Vec<String> = crate_files_filtered(&d.join("lib.rs"), true)
            .iter()
            .map(|f| f.0.strip_prefix(&d).unwrap().to_string_lossy().into_owned())
            .collect();
        with_test.sort();
        assert_eq!(with_test, ["lib.rs", "real.rs", "tests/mod.rs"]);
        let _ = std::fs::remove_dir_all(&d);
    }
}
