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
        if !src.is_char_boundary(i) {
            // Inside a character a step left (a lifetime-like `'` before a multi-byte character): its other bytes.
            i += 1;
        } else if c.is_ascii_whitespace() {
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
            i = match close {
                Some(k) => i + 3 + k,
                None if b.get(i + 2) == Some(&b'\'') => i + 3,
                None => i + 1,
            };
        } else if c.is_ascii_alphanumeric() || c == b'_' || c >= 0x80 {
            let k = src[i..].find(|ch: char| !(ch.is_alphanumeric() || ch == '_')).map_or(src.len(), |k| i + k);
            if k == i {
                // A character no word holds (a byte-order mark, an emoji): passed whole. (It was sliced by its
                // first byte, a panic for any file with one when `-L` makes the driver walk the crate's files.)
                i += src[i..].chars().next().map_or(1, char::len_utf8);
                continue;
            }
            v.push(Tok::Word(&src[i..k]));
            i = k;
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

/// The files the `mod name;` items of a file with text `src` name (`dir`: where its own module's children live), each
/// with the directory of its children.
fn children(dir: &Path, src: &str) -> Vec<(PathBuf, PathBuf)> {
    let t = tokens(src);
    let mut out = vec![];
    // The directories of the inline modules around the current token, and the brace depth each was opened at.
    let mut inline: Vec<(PathBuf, usize)> = vec![];
    let mut depth = 0usize;
    let mut path_attr: Option<&str> = None;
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
            }
            // `#[path = "x.rs"]` applies to the `mod` item it is on.
            Tok::Punct(b'#') if t.get(i + 1) == Some(&Tok::Punct(b'[')) => {
                if let (Some(Tok::Word("path")), Some(Tok::Punct(b'=')), Some(Tok::Str(p))) =
                    (t.get(i + 2), t.get(i + 3), t.get(i + 4))
                {
                    path_attr = Some(p);
                }
            }
            Tok::Word("mod") => {
                if let Some(Tok::Word(name)) = t.get(i + 1) {
                    let name = name.strip_prefix("r#").unwrap_or(name);
                    let here = inline.last().map_or(dir, |x| x.0.as_path());
                    match t.get(i + 2) {
                        Some(Tok::Punct(b';')) => {
                            let found = match path_attr {
                                Some(p) => Some(here.join(p)),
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
            }
            Tok::Punct(b';') => path_attr = None,
            _ => {}
        }
        i += 1;
    }
    out
}

/// The crate's files from its root `root`: the root first, then its modules' files, breadth first.
pub fn crate_files(root: &Path) -> Vec<(PathBuf, String)> {
    let Ok(src) = std::fs::read_to_string(root) else { return vec![] };
    let dir = root.parent().unwrap_or(Path::new(".")).to_path_buf();
    let mut out = vec![(root.to_path_buf(), src)];
    let mut queue = vec![(root.to_path_buf(), dir)];
    let mut seen = std::collections::HashSet::new();
    seen.insert(root.to_path_buf());
    while let Some((file, dir)) = queue.pop() {
        let src = match out.iter().find(|x| x.0 == file) {
            Some(x) => x.1.clone(),
            None => continue,
        };
        for (f, d) in children(&dir, &src) {
            if out.len() >= MAX_FILES || !seen.insert(f.clone()) {
                continue;
            }
            if let Ok(s) = std::fs::read_to_string(&f) {
                out.push((f.clone(), s));
                queue.push((f, d));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// Characters outside words (tests/ui `codemap_tests/utf8-bom.rs`, `codegen/issue-82833-slice-miscompile.rs`).
    #[test]
    fn non_word_characters() {
        let t = tokens("\u{feff}// c\nmod a; fn f() -> char { '😃' } const S: &str = \"😃\"; mod é😃b;");
        let words: Vec<&str> = t.iter().filter_map(|x| if let Tok::Word(w) = x { Some(*w) } else { None }).collect();
        assert_eq!(words, ["mod", "a", "fn", "f", "char", "const", "S", "str", "mod", "é", "b"]);
    }
}
