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
    let mut v = Vec::with_capacity(b.len() / 6);
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
        } else if b[i..].starts_with(b"//") {
            i = b[i + 2..].iter().position(|&x| x == b'\n').map_or(b.len(), |k| i + 2 + k);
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
        } else if (c == b'r' || c == b'b')
            && let Some((hashes, body)) = raw_str_start(b, i)
        {
            const CLOSE_SMALL: &[u8] = b"\"####";
            let owned;
            let close: &[u8] = if hashes <= 4 {
                &CLOSE_SMALL[..1 + hashes]
            } else {
                owned = std::iter::once(b'"').chain(std::iter::repeat_n(b'#', hashes)).collect::<Vec<u8>>();
                &owned
            };
            let end = if close.len() == 1 {
                b[body..].iter().position(|&x| x == b'"').map_or(b.len(), |k| body + k)
            } else {
                b[body..].windows(close.len()).position(|w| w == close).map_or(b.len(), |k| body + k)
            };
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
            let next = b.get(i + 1).copied();
            if next == Some(b'\\') {
                i = match b[i + 2..].iter().position(|&x| x == b'\'') {
                    Some(k) => i + 3 + k,
                    None => i + 1,
                };
            } else {
                let n = match next {
                    Some(x) if x < 0x80 => 1,
                    _ => src[i + 1..].chars().next().map_or(1, char::len_utf8),
                };
                i = if b.get(i + 1 + n) == Some(&b'\'') { i + 2 + n } else { i + 1 };
            }
        } else if c.is_ascii_alphanumeric() || c == b'_' {
            let mut k = i + 1;
            while k < b.len() && (b[k].is_ascii_alphanumeric() || b[k] == b'_') {
                k += 1;
            }
            if k < b.len() && b[k] >= 0x80 {
                k = src[k..].find(|ch: char| !(ch.is_alphanumeric() || ch == '_')).map_or(src.len(), |d| k + d);
            }
            v.push(Tok::Word(&src[i..k]));
            i = k;
        } else if c >= 0x80 {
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

/// The source files (`mod name;`, `include!("...")`) and data files (`include_str!("...")`, `include_bytes!("...")`)
/// named by a file with text `src` (`file_dir`: the file's parent directory, for `include*!` paths; `mod_dir`: where
/// its own module's children live). When `include_tests` is false, `#[cfg(test)]` modules are skipped.
fn children(file_dir: &Path, mod_dir: &Path, src: &str, include_tests: bool) -> (Vec<(PathBuf, PathBuf)>, Vec<PathBuf>) {
    // Fast path: every child source or data file requires either a `mod` item or an `include*!` macro.
    if !src.contains("mod") && !src.contains("include") {
        return (vec![], vec![]);
    }
    let t = tokens(src);
    let mut out = vec![];
    let mut data = vec![];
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
            Tok::Word(w @ ("include" | "include_str" | "include_bytes"))
                if t.get(i + 1) == Some(&Tok::Punct(b'!')) =>
            {
                if let (Some(Tok::Punct(open)), Some(Tok::Str(rel)), Some(Tok::Punct(close))) =
                    (t.get(i + 2), t.get(i + 3), t.get(i + 4))
                    && matches!((*open, *close), (b'(', b')') | (b'[', b']') | (b'{', b'}'))
                {
                    let p = file_dir.join(rel);
                    if p.is_file() {
                        if *w == "include" {
                            let here = inline.last().map_or(mod_dir, |x| x.0.as_path());
                            out.push((p, here.to_path_buf()));
                        } else {
                            data.push(p);
                        }
                    }
                    i += 4;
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
                    let here = inline.last().map_or(mod_dir, |x| x.0.as_path());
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
    (out, data)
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
    walk_crate(root, src, include_tests).0
}

/// Lists the crate's source files (modules + `include!`) and data files (`include_str!`/`include_bytes!`) for `.d`
/// dep-info without invoking `concorde_load::Loader`. Reuses `root_src` when already read by the caller.
pub fn crate_files_with_data(root: &Path, root_src: Option<&str>, include_tests: bool) -> (Vec<PathBuf>, Vec<PathBuf>) {
    let src = match root_src {
        Some(s) => s.to_string(),
        None => match std::fs::read_to_string(root) {
            Ok(s) => s,
            Err(_) => return (vec![], vec![]),
        },
    };
    let (files, data) = walk_crate(root, src, include_tests);
    (files.into_iter().map(|(p, _)| p).collect(), data)
}

fn walk_crate(root: &Path, root_src: String, include_tests: bool) -> (Vec<(PathBuf, String)>, Vec<PathBuf>) {
    let dir = root.parent().unwrap_or(Path::new(".")).to_path_buf();
    let mut out = vec![(root.to_path_buf(), root_src)];
    let mut data = vec![];
    let mut queue = vec![(0usize, dir)];
    let mut seen: concorde_cpu::FxSet<PathBuf> = concorde_cpu::FxSet::default();
    let mut seen_data: concorde_cpu::FxSet<PathBuf> = concorde_cpu::FxSet::default();
    seen.insert(root.to_path_buf());
    while let Some((idx, mod_dir)) = queue.pop() {
        let file_dir = out[idx].0.parent().unwrap_or(Path::new(".")).to_path_buf();
        let (next, next_data) = children(&file_dir, &mod_dir, &out[idx].1, include_tests);
        for d in next_data {
            if seen_data.insert(d.clone()) {
                data.push(d);
            }
        }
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
    (out, data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_ascii_outside_words() {
        let t = tokens("\u{feff}fn main() { let s = \"a😃b\"; /* 🤔 */ x\u{85}y; 'é'; ünï_1; foo_é; r####\"a\"####; r#####\"b\"##### }");
        let words: Vec<&str> = t.iter().filter_map(|t| if let Tok::Word(w) = t { Some(*w) } else { None }).collect();
        assert_eq!(words, ["fn", "main", "let", "s", "x", "y", "ünï_1", "foo_é"]);
        let strs: Vec<&str> = t.iter().filter_map(|t| if let Tok::Str(s) = t { Some(*s) } else { None }).collect();
        assert_eq!(strs, ["a😃b", "a", "b"]);
        // Fast skip returns empty for files containing neither `mod` nor `include`.
        assert_eq!(children(Path::new("."), Path::new("."), "pub fn add(a: i32, b: i32) -> i32 { a + b }", true), (vec![], vec![]));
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

    #[test]
    fn tracks_include_sources_and_data_files() {
        let d = std::env::temp_dir().join(format!("concorde-modwalk-inc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("sub")).unwrap();
        let root_src = "mod sub;\ninclude!(\"inc.rs\");\nconst B: &[u8] = include_bytes!(\"missing.bin\");\n";
        std::fs::write(d.join("lib.rs"), root_src).unwrap();
        std::fs::write(d.join("inc.rs"), "mod from_inc;\nconst S: &str = include_str!(\"hello.txt\");\n").unwrap();
        std::fs::write(d.join("from_inc.rs"), "").unwrap();
        std::fs::write(d.join("hello.txt"), "hi").unwrap();
        std::fs::write(d.join("sub.rs"), "mod leaf;\nconst D: &[u8] = include_bytes!(\"blob.bin\");\n").unwrap();
        std::fs::write(d.join("sub/leaf.rs"), "").unwrap();
        std::fs::write(d.join("blob.bin"), [1u8, 2, 3]).unwrap();
        let (files, data) = crate_files_with_data(&d.join("lib.rs"), Some(root_src), false);
        let mut files: Vec<String> =
            files.iter().map(|p| p.strip_prefix(&d).unwrap().to_string_lossy().into_owned()).collect();
        files.sort();
        let mut data: Vec<String> =
            data.iter().map(|p| p.strip_prefix(&d).unwrap().to_string_lossy().into_owned()).collect();
        data.sort();
        assert_eq!(files, ["from_inc.rs", "inc.rs", "lib.rs", "sub.rs", "sub/leaf.rs"]);
        assert_eq!(data, ["blob.bin", "hello.txt"]);
        let _ = std::fs::remove_dir_all(&d);
    }
}
