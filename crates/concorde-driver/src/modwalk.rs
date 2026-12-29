//! The source files of a crate as its `mod name;` items name them, read as text before anything is loaded: where the
//! library search (`libs.rs`) looks for `extern crate` items beyond the root file. Files are found as rustc finds them
//! (`#[path = ".."]`, `name.rs`, `name/mod.rs`, inline modules' directories), but cfgs are not evaluated, so a file a
//! false cfg removes is read too (at worst a library the program does not use is loaded).

use std::path::{Path, PathBuf};

/// At most this many files per crate.
const MAX_FILES: usize = 4096;

/// A word, a string literal's contents, or a punctuation character, from Rust source with its comments dropped.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Tok<'a> {
    Word(&'a str),
    Str(&'a str),
    Punct(u8),
}

/// Zero-allocation streaming Rust lexer cursor over `src` (skips comments, strings, raw strings, and char literals
/// identically to `tokens()`, without ever allocating a `Vec<Tok>`).
#[derive(Clone, Copy)]
struct Scan<'a> {
    src: &'a str,
    b: &'a [u8],
    i: usize,
}

impl<'a> Scan<'a> {
    #[inline]
    fn new(src: &'a str) -> Self {
        Self { src, b: src.as_bytes(), i: 0 }
    }

    #[inline]
    fn skip_raw_str(&mut self, hashes: usize, body: usize) -> &'a str {
        const CLOSE_SMALL: &[u8] = b"\"####";
        let owned;
        let close: &[u8] = if hashes <= 4 {
            &CLOSE_SMALL[..1 + hashes]
        } else {
            owned = std::iter::once(b'"').chain(std::iter::repeat_n(b'#', hashes)).collect::<Vec<u8>>();
            &owned
        };
        let end = if close.len() == 1 {
            self.b[body..].iter().position(|&x| x == b'"').map_or(self.b.len(), |k| body + k)
        } else {
            self.b[body..].windows(close.len()).position(|w| w == close).map_or(self.b.len(), |k| body + k)
        };
        self.i = (end + close.len()).min(self.b.len());
        &self.src[body..end]
    }

    #[inline]
    fn skip_str(&mut self) -> &'a str {
        let mut k = self.i + 1;
        while k < self.b.len() && self.b[k] != b'"' {
            k += if self.b[k] == b'\\' { 2 } else { 1 };
        }
        let s = &self.src[self.i + 1..k.min(self.b.len())];
        self.i = (k + 1).min(self.b.len());
        s
    }

    #[inline]
    fn skip_char_or_lifetime(&mut self) {
        let next = self.b.get(self.i + 1).copied();
        if next == Some(b'\\') {
            self.i = match self.b[self.i + 2..].iter().position(|&x| x == b'\'') {
                Some(k) => self.i + 3 + k,
                None => self.i + 1,
            };
        } else {
            let n = match next {
                Some(x) if x < 0x80 => 1,
                _ => self.src[self.i + 1..].chars().next().map_or(1, char::len_utf8),
            };
            self.i = if self.b.get(self.i + 1 + n) == Some(&b'\'') { self.i + 2 + n } else { self.i + 1 };
        }
    }

    #[inline]
    fn skip_block_comment(&mut self) {
        let mut depth = 0usize;
        while self.i < self.b.len() {
            if self.b[self.i..].starts_with(b"/*") {
                depth += 1;
                self.i += 2;
            } else if self.b[self.i..].starts_with(b"*/") {
                depth -= 1;
                self.i += 2;
                if depth == 0 {
                    break;
                }
            } else {
                self.i += 1;
            }
        }
    }

    fn next_tok(&mut self) -> Option<Tok<'a>> {
        let b = self.b;
        while self.i < b.len() {
            let c = b[self.i];
            if c.is_ascii_whitespace() {
                self.i += 1;
            } else if c == b'/' && b.get(self.i + 1) == Some(&b'/') {
                self.i = b[self.i + 2..].iter().position(|&x| x == b'\n').map_or(b.len(), |k| self.i + 2 + k);
            } else if c == b'/' && b.get(self.i + 1) == Some(&b'*') {
                self.skip_block_comment();
            } else if (c == b'r' || c == b'b')
                && let Some((hashes, body)) = raw_str_start(b, self.i)
            {
                return Some(Tok::Str(self.skip_raw_str(hashes, body)));
            } else if c == b'r'
                && b.get(self.i + 1) == Some(&b'#')
                && b.get(self.i + 2).is_some_and(|&x| x.is_ascii_alphabetic() || x == b'_' || x >= 0x80)
            {
                let start = self.i;
                let mut k = start + 2;
                while k < b.len() && (b[k].is_ascii_alphanumeric() || b[k] == b'_') {
                    k += 1;
                }
                if k < b.len() && b[k] >= 0x80 {
                    k = self.src[k..].find(|ch: char| !(ch.is_alphanumeric() || ch == '_')).map_or(self.src.len(), |d| k + d);
                }
                self.i = k;
                return Some(Tok::Word(&self.src[start..k]));
            } else if c == b'"' {
                return Some(Tok::Str(self.skip_str()));
            } else if c == b'\'' {
                self.skip_char_or_lifetime();
            } else if c.is_ascii_alphanumeric() || c == b'_' {
                let start = self.i;
                let mut k = start + 1;
                while k < b.len() && (b[k].is_ascii_alphanumeric() || b[k] == b'_') {
                    k += 1;
                }
                if k < b.len() && b[k] >= 0x80 {
                    k = self.src[k..].find(|ch: char| !(ch.is_alphanumeric() || ch == '_')).map_or(self.src.len(), |d| k + d);
                }
                self.i = k;
                return Some(Tok::Word(&self.src[start..k]));
            } else if c >= 0x80 {
                let k = self.src[self.i..].find(|ch: char| !(ch.is_alphanumeric() || ch == '_')).map_or(self.src.len(), |k| self.i + k);
                if k > self.i {
                    let w = &self.src[self.i..k];
                    self.i = k;
                    return Some(Tok::Word(w));
                }
                // A non-ASCII character outside words (a BOM, an emoji, `\u{85}`): skipped whole, so `i` stays on a
                // character boundary (one byte in, `src[i..]` panicked).
                self.i += self.src[self.i..].chars().next().map_or(1, char::len_utf8);
            } else {
                self.i += 1;
                return Some(Tok::Punct(c));
            }
        }
        None
    }

    /// Fast streaming scan for `children()`: skips comments, strings, char literals, whitespace, numbers,
    /// punctuation, and non-keyword identifiers in a tight byte loop, yielding ONLY `{`, `}`, `;`, `#`,
    /// `mod`, `include`, `include_str`, and `include_bytes`.
    fn next_interesting(&mut self) -> Option<Tok<'a>> {
        let b = self.b;
        let n = b.len();
        while self.i < n {
            let c = b[self.i];
            match c {
                b'{' | b'}' | b';' | b'#' => {
                    self.i += 1;
                    return Some(Tok::Punct(c));
                }
                b'/' if b.get(self.i + 1) == Some(&b'/') => {
                    self.i = b[self.i + 2..].iter().position(|&x| x == b'\n').map_or(n, |k| self.i + 2 + k);
                }
                b'/' if b.get(self.i + 1) == Some(&b'*') => self.skip_block_comment(),
                b'r' | b'b' if raw_str_start(b, self.i).is_some() => {
                    if let Some((hashes, body)) = raw_str_start(b, self.i) {
                        self.skip_raw_str(hashes, body);
                    }
                }
                b'"' => {
                    self.skip_str();
                }
                b'\'' => self.skip_char_or_lifetime(),
                b'm' | b'i' => {
                    let start = self.i;
                    let mut k = start + 1;
                    while k < n && (b[k].is_ascii_alphanumeric() || b[k] == b'_') {
                        k += 1;
                    }
                    if k < n && b[k] >= 0x80 {
                        k = self.src[k..].find(|ch: char| !(ch.is_alphanumeric() || ch == '_')).map_or(n, |d| k + d);
                    }
                    self.i = k;
                    let w = &self.src[start..k];
                    if matches!(w, "mod" | "include" | "include_str" | "include_bytes") {
                        return Some(Tok::Word(w));
                    }
                }
                c if c.is_ascii_alphanumeric() || c == b'_' => {
                    let mut k = self.i + 1;
                    while k < n && (b[k].is_ascii_alphanumeric() || b[k] == b'_') {
                        k += 1;
                    }
                    if k < n && b[k] >= 0x80 {
                        k = self.src[k..].find(|ch: char| !(ch.is_alphanumeric() || ch == '_')).map_or(n, |d| k + d);
                    }
                    self.i = k;
                }
                c if c >= 0x80 => {
                    let k = self.src[self.i..].find(|ch: char| !(ch.is_alphanumeric() || ch == '_')).map_or(n, |d| self.i + d);
                    if k > self.i {
                        self.i = k;
                    } else {
                        self.i += self.src[self.i..].chars().next().map_or(1, char::len_utf8);
                    }
                }
                _ => self.i += 1,
            }
        }
        None
    }

    /// Skips balanced `{ ... }` after the opening `{` has been consumed, ignoring braces inside comments/strings/chars.
    fn skip_brace_body(&mut self) {
        let mut d = 1usize;
        let b = self.b;
        while self.i < b.len() && d > 0 {
            let c = b[self.i];
            match c {
                b'{' => {
                    d += 1;
                    self.i += 1;
                }
                b'}' => {
                    d -= 1;
                    self.i += 1;
                }
                b'/' if b.get(self.i + 1) == Some(&b'/') => {
                    self.i = b[self.i + 2..].iter().position(|&x| x == b'\n').map_or(b.len(), |k| self.i + 2 + k);
                }
                b'/' if b.get(self.i + 1) == Some(&b'*') => self.skip_block_comment(),
                b'r' | b'b' if raw_str_start(b, self.i).is_some() => {
                    if let Some((hashes, body)) = raw_str_start(b, self.i) {
                        self.skip_raw_str(hashes, body);
                    }
                }
                b'"' => {
                    self.skip_str();
                }
                b'\'' => self.skip_char_or_lifetime(),
                _ if c >= 0x80 => {
                    self.i += self.src[self.i..].chars().next().map_or(1, char::len_utf8);
                }
                _ => self.i += 1,
            }
        }
    }
}

#[cfg(test)]
fn tokens(src: &str) -> Vec<Tok<'_>> {
    let mut scan = Scan::new(src);
    let mut v = Vec::with_capacity(src.len() / 6);
    while let Some(t) = scan.next_tok() {
        v.push(t);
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

/// Whether the attribute tokens starting after `#[` are `cfg(test)` / `cfg(all(..., test, ...))` (skipped when
/// `!include_tests`), or unconditionally false `cfg(any())` / `cfg_attr(all(), cfg(any()))` / `cfg_attr(all(), cfg(test))`.
fn is_skip_mod_attr(t: &[Tok<'_>], at: usize, include_tests: bool) -> bool {
    if t.get(at) == Some(&Tok::Word("cfg")) && t.get(at + 1) == Some(&Tok::Punct(b'(')) {
        if t.get(at + 2) == Some(&Tok::Word("any"))
            && t.get(at + 3) == Some(&Tok::Punct(b'('))
            && t.get(at + 4) == Some(&Tok::Punct(b')'))
            && t.get(at + 5) == Some(&Tok::Punct(b')'))
        {
            return true;
        }
        if !include_tests {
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
        }
    } else if t.get(at) == Some(&Tok::Word("cfg_attr"))
        && t.get(at + 1) == Some(&Tok::Punct(b'('))
        && t.get(at + 2) == Some(&Tok::Word("all"))
        && t.get(at + 3) == Some(&Tok::Punct(b'('))
        && t.get(at + 4) == Some(&Tok::Punct(b')'))
        && t.get(at + 5) == Some(&Tok::Punct(b','))
    {
        return is_skip_mod_attr(t, at + 6, include_tests);
    }
    false
}

#[inline]
fn is_ascii_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Zero-allocation whole-word pre-filter: returns `true` iff `src` contains a standalone `mod` keyword or an
/// `include`/`include_str`/`include_bytes` identifier followed (possibly after whitespace) by `!`.
/// Uses `str::find` (SIMD/Two-Way substring search) to reject ~80% of Rust files in `< 1 µs`.
fn has_mod_or_include_keyword(src: &str) -> bool {
    let b = src.as_bytes();
    let n = b.len();
    let mut pos = 0usize;
    while let Some(off) = src[pos..].find("mod") {
        let i = pos + off;
        let after = i + 3;
        if (i == 0 || !is_ascii_ident_byte(b[i - 1])) && (after == n || !is_ascii_ident_byte(b[after])) {
            return true;
        }
        pos = after;
    }
    pos = 0;
    while let Some(off) = src[pos..].find("include") {
        let i = pos + off;
        let base = i + 7;
        if i == 0 || !is_ascii_ident_byte(b[i - 1]) {
            let rest = &b[base..];
            let after = if rest.starts_with(b"_str") {
                base + 4
            } else if rest.starts_with(b"_bytes") {
                base + 6
            } else {
                base
            };
            if after == n || !is_ascii_ident_byte(b[after]) {
                let mut k = after;
                while k < n && b[k].is_ascii_whitespace() {
                    k += 1;
                }
                if b.get(k) == Some(&b'!') {
                    return true;
                }
            }
        }
        pos = base;
    }
    false
}

/// Extracts every `path = "..."` target from an attribute token slice, including unconditional `#[path = "..."]`,
/// conditional `#[cfg_attr(<cond>, path = "...")]`, multi-item `#[cfg_attr(<cond>, allow(...), path = "...")]`, and
/// nested `cfg_attr` attributes. Returns `true` iff an unconditional top-level `#[path = "..."]` was found.
fn extract_path_attrs<'a>(t: &[Tok<'a>], out: &mut Vec<&'a str>) -> bool {
    if let (Some(Tok::Word("path")), Some(Tok::Punct(b'=')), Some(Tok::Str(p))) =
        (t.first(), t.get(1), t.get(2))
    {
        if !out.contains(p) {
            out.push(p);
        }
        return true;
    }
    if t.first() == Some(&Tok::Word("cfg_attr")) && t.get(1) == Some(&Tok::Punct(b'(')) {
        // Skip `<cond>` up to the first top-level `,` inside `cfg_attr(<cond>, <attr>...)`.
        let mut depth = 1usize;
        let mut k = 2usize;
        let mut first_comma = None;
        while k < t.len() && depth > 0 {
            match t[k] {
                Tok::Punct(b'(' | b'[' | b'{') => depth += 1,
                Tok::Punct(b')' | b']' | b'}') => depth -= 1,
                Tok::Punct(b',') if depth == 1 => {
                    first_comma = Some(k);
                    break;
                }
                _ => {}
            }
            k += 1;
        }
        let Some(mut start) = first_comma.map(|c| c + 1) else {
            return false;
        };
        // Walk each top-level comma-separated sub-attribute inside `cfg_attr(...)`.
        depth = 1;
        let mut i = start;
        while i < t.len() && depth > 0 {
            match t[i] {
                Tok::Punct(b'(' | b'[' | b'{') => depth += 1,
                Tok::Punct(b')' | b']' | b'}') => {
                    depth -= 1;
                    if depth == 0 {
                        if start < i {
                            extract_path_attrs(&t[start..i], out);
                        }
                        break;
                    }
                }
                Tok::Punct(b',') if depth == 1 => {
                    if start < i {
                        extract_path_attrs(&t[start..i], out);
                    }
                    start = i + 1;
                }
                _ => {}
            }
            i += 1;
        }
    }
    false
}

/// The source files (`mod name;`, `include!("...")`) and data files (`include_str!("...")`, `include_bytes!("...")`)
/// named by a file with text `src` (`file_dir`: the file's parent directory, for `include*!` paths; `mod_dir`: where
/// its own module's children live). When `include_tests` is false, `#[cfg(test)]` modules are skipped.
fn children(file_dir: &Path, mod_dir: &Path, src: &str, include_tests: bool) -> (Vec<(PathBuf, PathBuf)>, Vec<PathBuf>) {
    // Fast path: every child source or data file requires a standalone `mod` keyword or `include*!` macro.
    if !has_mod_or_include_keyword(src) {
        return (vec![], vec![]);
    }
    let mut scan = Scan::new(src);
    let mut out = vec![];
    let mut data = vec![];
    // The directories of the inline modules around the current token, and the brace depth each was opened at.
    let mut inline: Vec<(PathBuf, usize)> = vec![];
    let mut depth = 0usize;
    let mut path_attrs: Vec<&str> = Vec::new();
    let mut has_uncond_path = false;
    let mut skip_mod = false;

    while let Some(tok) = scan.next_interesting() {
        match tok {
            Tok::Punct(b'{') => depth += 1,
            Tok::Punct(b'}') => {
                depth = depth.saturating_sub(1);
                if inline.last().is_some_and(|x| x.1 == depth) {
                    inline.pop();
                }
                path_attrs.clear();
                has_uncond_path = false;
                skip_mod = false;
            }
            // `#[path = "x.rs"]`, `#[cfg_attr(..., path = "x.rs")]`, `#[cfg(test)]`, and
            // `#[cfg_attr(all(), cfg(any()))]` apply to the `mod` item they precede.
            Tok::Punct(b'#') => {
                let mut peek = scan;
                if peek.next_tok() == Some(Tok::Punct(b'[')) {
                    let mut small = [Tok::Punct(0); 24];
                    let mut n_small = 0usize;
                    let mut overflow: Vec<Tok<'_>> = Vec::new();
                    let mut bdepth = 1usize;
                    let mut attr_scan = peek;
                    while let Some(at) = attr_scan.next_tok() {
                        match at {
                            Tok::Punct(b'[') => bdepth += 1,
                            Tok::Punct(b']') => {
                                bdepth -= 1;
                                if bdepth == 0 {
                                    break;
                                }
                            }
                            _ => {}
                        }
                        if overflow.is_empty() {
                            if n_small < small.len() {
                                small[n_small] = at;
                                n_small += 1;
                            } else {
                                overflow.extend_from_slice(&small);
                                overflow.push(at);
                            }
                        } else {
                            overflow.push(at);
                        }
                    }
                    let slice: &[Tok<'_>] = if overflow.is_empty() { &small[..n_small] } else { &overflow };
                    if extract_path_attrs(slice, &mut path_attrs) {
                        has_uncond_path = true;
                    } else if is_skip_mod_attr(slice, 0, include_tests) {
                        skip_mod = true;
                    }
                    scan = attr_scan;
                }
            }
            Tok::Word(w @ ("include" | "include_str" | "include_bytes")) => {
                let mut peek = scan;
                if peek.next_tok() == Some(Tok::Punct(b'!'))
                    && let (Some(Tok::Punct(open)), Some(Tok::Str(rel)), Some(Tok::Punct(close))) =
                        (peek.next_tok(), peek.next_tok(), peek.next_tok())
                    && matches!((open, close), (b'(', b')') | (b'[', b']') | (b'{', b'}'))
                {
                    let p = file_dir.join(rel);
                    if p.is_file() {
                        if w == "include" {
                            let here = inline.last().map_or(mod_dir, |x| x.0.as_path());
                            out.push((p, here.to_path_buf()));
                        } else {
                            data.push(p);
                        }
                    }
                    scan = peek;
                }
            }
            Tok::Word("mod") => {
                let mut peek = scan;
                if let Some(Tok::Word(name)) = peek.next_tok() {
                    if skip_mod {
                        let mut p2 = peek;
                        if p2.next_tok() == Some(Tok::Punct(b'{')) {
                            p2.skip_brace_body();
                            scan = p2;
                        } else {
                            scan = peek;
                        }
                        path_attrs.clear();
                        has_uncond_path = false;
                        skip_mod = false;
                        continue;
                    }
                    let name = name.strip_prefix("r#").unwrap_or(name);
                    let here = inline.last().map_or(mod_dir, |x| x.0.as_path());
                    let mut p2 = peek;
                    match p2.next_tok() {
                        Some(Tok::Punct(b';')) => {
                            for &p in &path_attrs {
                                let f = here.join(p);
                                if f.is_file() {
                                    let stem_dir = f.parent().unwrap_or(here).to_path_buf();
                                    out.push((f, stem_dir));
                                }
                            }
                            if !has_uncond_path {
                                let f = here.join(format!("{name}.rs"));
                                let found = if f.is_file() {
                                    Some(f)
                                } else {
                                    let m = here.join(name).join("mod.rs");
                                    m.is_file().then_some(m)
                                };
                                if let Some(f) = found {
                                    let stem_dir = if f.file_name().is_some_and(|n| n == "mod.rs") {
                                        f.parent().unwrap_or(here).to_path_buf()
                                    } else {
                                        here.join(name)
                                    };
                                    out.push((f, stem_dir));
                                }
                            }
                            scan = p2;
                        }
                        Some(Tok::Punct(b'{')) => {
                            let d = match path_attrs.last() {
                                Some(p) => here.join(p),
                                None => here.join(name),
                            };
                            inline.push((d, depth));
                            depth += 1;
                            scan = p2;
                        }
                        _ => {
                            scan = peek;
                        }
                    }
                }
                path_attrs.clear();
                has_uncond_path = false;
                skip_mod = false;
            }
            Tok::Punct(b';') => {
                path_attrs.clear();
                has_uncond_path = false;
                skip_mod = false;
            }
            _ => {}
        }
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

/// Streams every source file in the crate rooted at `root` (reusing `root_src` without cloning or buffering all
/// module texts in memory), invoking `on_file(&path, &src)` once per visited source file and returning
/// `(source_files, data_files)` for `.d` dep-info in a single disk pass.
#[cfg(test)]
pub fn walk_crate_stream(
    root: &Path,
    root_src: &str,
    include_tests: bool,
    mut on_file: impl FnMut(&Path, &str),
) -> (Vec<PathBuf>, Vec<PathBuf>) {
    on_file(root, root_src);
    let mut files = vec![root.to_path_buf()];
    let mut data: Vec<PathBuf> = Vec::new();
    if !has_mod_or_include_keyword(root_src) {
        return (files, data);
    }
    let dir = root.parent().unwrap_or(Path::new(".")).to_path_buf();
    let (next, d0) = children(&dir, &dir, root_src, include_tests);
    data.extend(d0);
    let mut seen: concorde_cpu::FxSet<PathBuf> = concorde_cpu::FxSet::default();
    seen.insert(root.to_path_buf());
    let mut queue: Vec<(PathBuf, PathBuf)> = Vec::new();
    for (f, d) in next {
        if seen.len() < MAX_FILES && seen.insert(f.clone()) {
            queue.push((f, d));
        }
    }
    let mut head = 0usize;
    while head < queue.len() {
        let (file, mod_dir) = queue[head].clone();
        head += 1;
        let Ok(src) = std::fs::read_to_string(&file) else { continue };
        on_file(&file, &src);
        let file_dir = file.parent().unwrap_or(Path::new("."));
        let (next, more_data) = children(file_dir, &mod_dir, &src, include_tests);
        data.extend(more_data);
        for (f, d) in next {
            if seen.len() < MAX_FILES && seen.insert(f.clone()) {
                queue.push((f, d));
            }
        }
        files.push(file);
    }
    (files, data)
}

/// Like [`walk_crate_stream`], processing BFS waves of `>= 12` files in parallel across up to `cpu_threads.clamp(1, 8)`
/// scoped threads (speeding up giant Cargo library manifests like `rustc_middle`/`rustc_hir`/`rustc_ast` on Cargo's
/// serial `.rmeta` pipeline chain with zero thread spawn on small crates and 100% deterministic BFS ordering).
pub fn walk_crate_stream_par<R: Send>(
    root: &Path,
    root_src: &str,
    include_tests: bool,
    on_file: impl Fn(&Path, &str) -> R + Sync,
) -> (Vec<PathBuf>, Vec<PathBuf>, Vec<R>) {
    let mut results = vec![on_file(root, root_src)];
    let mut files = vec![root.to_path_buf()];
    let mut data: Vec<PathBuf> = Vec::new();
    if !has_mod_or_include_keyword(root_src) {
        return (files, data, results);
    }
    let dir = root.parent().unwrap_or(Path::new(".")).to_path_buf();
    let (next, d0) = children(&dir, &dir, root_src, include_tests);
    data.extend(d0);
    let mut seen: concorde_cpu::FxSet<PathBuf> = concorde_cpu::FxSet::default();
    seen.insert(root.to_path_buf());
    let mut wave: Vec<(PathBuf, PathBuf)> = Vec::new();
    for (f, d) in next {
        if seen.len() < MAX_FILES && seen.insert(f.clone()) {
            wave.push((f, d));
        }
    }
    type WaveItem<R> = Option<(PathBuf, R, Vec<(PathBuf, PathBuf)>, Vec<PathBuf>)>;
    let process_one = |(file, mod_dir): &(PathBuf, PathBuf)| -> WaveItem<R> {
        let src = std::fs::read_to_string(file).ok()?;
        let r = on_file(file, &src);
        let file_dir = file.parent().unwrap_or(Path::new("."));
        let (next, more_data) = children(file_dir, mod_dir, &src, include_tests);
        Some((file.clone(), r, next, more_data))
    };
    let max_workers = concorde_cpu::Capabilities::global().cpu_threads.clamp(1, 8);
    while !wave.is_empty() {
        let done: Vec<WaveItem<R>> = if wave.len() >= 12 && max_workers >= 2 {
            let workers = max_workers.min(wave.len().div_ceil(4));
            let per = wave.len().div_ceil(workers);
            let proc_ref = &process_one;
            let parts: Vec<Vec<WaveItem<R>>> = std::thread::scope(|sc| {
                let mut chunks = wave.chunks(per);
                let first = chunks.next().unwrap();
                let hs: Vec<_> = chunks
                    .map(|ch| sc.spawn(move || ch.iter().map(proc_ref).collect::<Vec<_>>()))
                    .collect();
                let mut out = Vec::with_capacity(workers);
                out.push(first.iter().map(proc_ref).collect());
                out.extend(hs.into_iter().map(|h| h.join().expect("modwalk wave worker")));
                out
            });
            parts.into_iter().flatten().collect()
        } else {
            wave.iter().map(&process_one).collect()
        };
        let mut next_wave = Vec::new();
        for item in done.into_iter().flatten() {
            let (file, r, next, more_data) = item;
            results.push(r);
            data.extend(more_data);
            for (f, d) in next {
                if seen.len() < MAX_FILES && seen.insert(f.clone()) {
                    next_wave.push((f, d));
                }
            }
            files.push(file);
        }
        wave = next_wave;
    }
    (files, data, results)
}

/// Lists the crate's source files (modules + `include!`) and data files (`include_str!`/`include_bytes!`) for `.d`
/// dep-info without invoking `concorde_load::Loader`. Reuses `root_src` when already read by the caller.
pub fn crate_files_with_data(root: &Path, root_src: Option<&str>, include_tests: bool) -> (Vec<PathBuf>, Vec<PathBuf>) {
    match root_src {
        Some(s) => {
            let (files, data, _) = walk_crate_stream_par(root, s, include_tests, |_, _| ());
            (files, data)
        }
        None => match std::fs::read_to_string(root) {
            Ok(s) => {
                let (files, data, _) = walk_crate_stream_par(root, &s, include_tests, |_, _| ());
                (files, data)
            }
            Err(_) => (vec![], vec![]),
        },
    }
}

/// Fast-path submodule-free check exposed for `libs` / `pipeline` (`FTLC #8` skip `modwalk` when root has no `mod`/
/// `include!` items).
pub(crate) fn has_submodules_or_includes(src: &str) -> bool {
    has_mod_or_include_keyword(src)
}

/// Conservatively detects a crate's minimal [`concorde_load::StdTier`] (plus whether any crate file mentions
/// `panic_handler` when `need_panic` is true), reusing `root_src` and returning `StdTier::FullStd` immediately on
/// normal `std` crates with zero disk reads.
pub fn scan_crate_std_tier_and_panic(
    root: &Path,
    root_src: &str,
    include_tests: bool,
    features: &[String],
    cfgs: &[String],
    need_panic: bool,
) -> (concorde_load::StdTier, bool) {
    use concorde_load::StdTier;
    let mut tier = concorde_load::detect_crate_std_tier(root_src.as_bytes(), [], features, cfgs);
    if tier == StdTier::FullStd {
        return (StdTier::FullStd, false);
    }
    let mut has_panic = need_panic && root_src.contains("panic_handler");
    if !has_mod_or_include_keyword(root_src) {
        return (tier, has_panic);
    }
    let dir = root.parent().unwrap_or(Path::new(".")).to_path_buf();
    let (next, _) = children(&dir, &dir, root_src, include_tests);
    let mut seen: concorde_cpu::FxSet<PathBuf> = concorde_cpu::FxSet::default();
    seen.insert(root.to_path_buf());
    let mut queue: Vec<(PathBuf, PathBuf)> = Vec::new();
    for (f, d) in next {
        if seen.len() < MAX_FILES && seen.insert(f.clone()) {
            queue.push((f, d));
        }
    }
    while let Some((file, mod_dir)) = queue.pop() {
        let Ok(src) = std::fs::read_to_string(&file) else { continue };
        let sub_tier = concorde_load::detect_crate_std_tier(b"#![no_std]\n", [src.as_bytes()], features, cfgs);
        tier = tier.max(sub_tier);
        if tier == StdTier::FullStd {
            return (StdTier::FullStd, has_panic);
        }
        if need_panic && !has_panic && src.contains("panic_handler") {
            has_panic = true;
        }
        let file_dir = file.parent().unwrap_or(Path::new("."));
        let (next, _) = children(file_dir, &mod_dir, &src, include_tests);
        for (f, d) in next {
            if seen.len() < MAX_FILES && seen.insert(f.clone()) {
                queue.push((f, d));
            }
        }
    }
    (tier, has_panic)
}

/// Scans the crate rooted at `root` (reusing already-read `root_src`) for active `extern crate test` and
/// `extern crate proc_macro` under `(cfgs, target)`, stopping early once all requested flags (`want_test`, `want_pm`)
/// are found and skipping comments, strings, and `#[cfg(...)]`-disabled items/modules (e.g. `#[cfg(test)]`).
pub fn scan_sysroot_externs_with_cfgs(
    root: &Path,
    root_src: &str,
    include_tests: bool,
    cfgs: &[String],
    target: concorde_load::TargetSpec,
    want_test: bool,
    want_pm: bool,
) -> (bool, bool) {
    let (mut found_test, mut found_pm) = (false, false);
    let check = |src: &str, ft: &mut bool, fp: &mut bool| {
        if (!want_test || *ft) && (!want_pm || *fp) {
            return;
        }
        let (t, pm) = crate::libs::sysroot_extern_flags_active(src, cfgs, target);
        if want_test {
            *ft |= t;
        }
        if want_pm {
            *fp |= pm;
        }
    };
    check(root_src, &mut found_test, &mut found_pm);
    if (!want_test || found_test) && (!want_pm || found_pm) {
        return (found_test, found_pm);
    }
    if !has_mod_or_include_keyword(root_src) {
        return (found_test, found_pm);
    }
    let dir = root.parent().unwrap_or(Path::new(".")).to_path_buf();
    let (next, _) = children(&dir, &dir, root_src, include_tests);
    let mut seen: concorde_cpu::FxSet<PathBuf> = concorde_cpu::FxSet::default();
    seen.insert(root.to_path_buf());
    let mut queue: Vec<(PathBuf, PathBuf)> = Vec::new();
    for (f, d) in next {
        if seen.len() < MAX_FILES && seen.insert(f.clone()) {
            queue.push((f, d));
        }
    }
    while let Some((file, mod_dir)) = queue.pop() {
        let Ok(src) = std::fs::read_to_string(&file) else { continue };
        check(&src, &mut found_test, &mut found_pm);
        if (!want_test || found_test) && (!want_pm || found_pm) {
            return (found_test, found_pm);
        }
        let file_dir = file.parent().unwrap_or(Path::new("."));
        let (next, _) = children(file_dir, &mod_dir, &src, include_tests);
        for (f, d) in next {
            if seen.len() < MAX_FILES && seen.insert(f.clone()) {
                queue.push((f, d));
            }
        }
    }
    (found_test, found_pm)
}

/// Walks non-test (when `!include_tests`) source files of the crate rooted at `root`, stopping early as soon as
/// `pred(src)` returns `true`. Returns `Err(())` if `root` itself cannot be read so callers can fail conservatively.
pub fn crate_files_any(root: &Path, include_tests: bool, mut pred: impl FnMut(&str) -> bool) -> Result<bool, ()> {
    let root_src = std::fs::read_to_string(root).map_err(|_| ())?;
    if pred(&root_src) {
        return Ok(true);
    }
    if !has_mod_or_include_keyword(&root_src) {
        return Ok(false);
    }
    let dir = root.parent().unwrap_or(Path::new(".")).to_path_buf();
    let (next, _) = children(&dir, &dir, &root_src, include_tests);
    let mut seen: concorde_cpu::FxSet<PathBuf> = concorde_cpu::FxSet::default();
    seen.insert(root.to_path_buf());
    let mut queue: Vec<(PathBuf, PathBuf)> = Vec::new();
    for (f, d) in next {
        if seen.len() < MAX_FILES && seen.insert(f.clone()) {
            queue.push((f, d));
        }
    }
    while let Some((file, mod_dir)) = queue.pop() {
        let Ok(src) = std::fs::read_to_string(&file) else { continue };
        if pred(&src) {
            return Ok(true);
        }
        let file_dir = file.parent().unwrap_or(Path::new("."));
        let (next, _) = children(file_dir, &mod_dir, &src, include_tests);
        for (f, d) in next {
            if seen.len() < MAX_FILES && seen.insert(f.clone()) {
                queue.push((f, d));
            }
        }
    }
    Ok(false)
}

#[cfg(test)]
#[cfg(test)]
pub fn scan_sysroot_externs(
    root: &Path,
    root_src: &str,
    include_tests: bool,
    want_test: bool,
    want_pm: bool,
) -> (bool, bool) {
    let cfgs: Vec<String> = if include_tests { vec!["test".into()] } else { Vec::new() };
    scan_sysroot_externs_with_cfgs(root, root_src, include_tests, &cfgs, concorde_load::TargetSpec::HOST, want_test, want_pm)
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

    fn rel_sorted(base: &Path, paths: impl Iterator<Item = impl AsRef<Path>>) -> Vec<String> {
        let mut out: Vec<String> =
            paths.map(|p| p.as_ref().strip_prefix(base).unwrap().to_string_lossy().into_owned()).collect();
        out.sort();
        out
    }

    #[test]
    fn non_ascii_outside_words() {
        let t = tokens("\u{feff}fn main() { let s = \"a😃b\"; /* 🤔 */ x\u{85}y; 'é'; ünï_1; foo_é; r####\"a\"####; r#####\"b\"##### }");
        let words: Vec<&str> = t.iter().filter_map(|t| if let Tok::Word(w) = t { Some(*w) } else { None }).collect();
        assert_eq!(words, ["fn", "main", "let", "s", "x", "y", "ünï_1", "foo_é"]);
        let strs: Vec<&str> = t.iter().filter_map(|t| if let Tok::Str(s) = t { Some(*s) } else { None }).collect();
        assert_eq!(strs, ["a😃b", "a", "b"]);
        assert_eq!(children(Path::new("."), Path::new("."), "pub fn add(a: i32, b: i32) -> i32 { a + b }", true), (vec![], vec![]));
    }

    #[test]
    fn finds_module_files() {
        let d = std::env::temp_dir().join(format!("concorde-modwalk-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        for sub in ["a/b", "c", "inl/deep"] {
            std::fs::create_dir_all(d.join(sub)).unwrap();
        }
        for (p, s) in [
            ("lib.rs", "// mod commented;\nmod a; #[cfg(x)] mod c;\n#[path = \"other.rs\"] mod renamed;\nmod inl { mod deep; }\nconst S: &str = \"mod fake;\"; fn f() { let r = r#\"mod raw;\"#; }"),
            ("a.rs", "pub mod b; extern crate one;"), ("a/b.rs", "extern crate two;"), ("c/mod.rs", "mod d;"),
            ("c/d.rs", ""), ("other.rs", ""), ("inl/deep.rs", ""),
        ] {
            std::fs::write(d.join(p), s).unwrap();
        }
        let found = crate_files(&d.join("lib.rs"));
        assert_eq!(rel_sorted(&d, found.iter().map(|f| &f.0)), ["a.rs", "a/b.rs", "c/d.rs", "c/mod.rs", "inl/deep.rs", "lib.rs", "other.rs"]);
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
             #[cfg_attr(all(), cfg(any()))]\nmod nonexistent;\n\
             #[cfg_attr(all(), cfg(any()))]\nmod dead_existing;\n\
             #[path = \"does_not_exist.rs\"]\n#[cfg(windows)]\nmod win;\n",
        ).unwrap();
        std::fs::write(d.join("real.rs"), "").unwrap();
        std::fs::write(d.join("dead_existing.rs"), "extern crate test;\n").unwrap();
        std::fs::write(d.join("tests/mod.rs"), "").unwrap();
        assert_eq!(rel_sorted(&d, crate_files_filtered(&d.join("lib.rs"), false).iter().map(|f| &f.0)), ["lib.rs", "real.rs"]);
        assert_eq!(rel_sorted(&d, crate_files_filtered(&d.join("lib.rs"), true).iter().map(|f| &f.0)), ["lib.rs", "real.rs", "tests/mod.rs"]);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn tracks_include_sources_and_data_files() {
        let d = std::env::temp_dir().join(format!("concorde-modwalk-inc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("sub")).unwrap();
        let root_src = "mod sub;\ninclude!(\"inc.rs\");\nconst B: &[u8] = include_bytes!(\"missing.bin\");\n";
        for (p, s) in [
            ("lib.rs", root_src),
            ("inc.rs", "mod from_inc;\nconst S: &str = include_str!(\"hello.txt\");\n"),
            ("from_inc.rs", ""), ("hello.txt", "hi"),
            ("sub.rs", "mod leaf;\nconst D: &[u8] = include_bytes!(\"blob.bin\");\n"),
            ("sub/leaf.rs", ""),
        ] {
            std::fs::write(d.join(p), s).unwrap();
        }
        std::fs::write(d.join("blob.bin"), [1u8, 2, 3]).unwrap();
        let (files, data) = crate_files_with_data(&d.join("lib.rs"), Some(root_src), false);
        assert_eq!(rel_sorted(&d, files.iter()), ["from_inc.rs", "inc.rs", "lib.rs", "sub.rs", "sub/leaf.rs"]);
        assert_eq!(rel_sorted(&d, data.iter()), ["blob.bin", "hello.txt"]);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn scans_sysroot_externs_skipping_cfg_test_when_not_testing() {
        let d = std::env::temp_dir().join(format!("concorde-modwalk-sysext-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let root_src = "mod sub;\n#[cfg(test)]\nmod benches;\nfn main() {}\n";
        std::fs::write(d.join("main.rs"), root_src).unwrap();
        std::fs::write(d.join("sub.rs"), "pub fn ok() {}\n").unwrap();
        std::fs::write(d.join("benches.rs"), "extern crate test;\n").unwrap();
        let root = d.join("main.rs");

        // Non-test build skips `#[cfg(test)] mod benches;` -> does not pull in `library/test`.
        assert_eq!(scan_sysroot_externs(&root, root_src, false, true, true), (false, false));
        // Test build visits `benches.rs` -> finds `extern crate test`.
        assert_eq!(scan_sysroot_externs(&root, root_src, true, true, true), (true, false));
        // Submodule `extern crate proc_macro` is detected even in non-test builds.
        std::fs::write(d.join("sub.rs"), "extern crate proc_macro;\n").unwrap();
        assert_eq!(scan_sysroot_externs(&root, root_src, false, true, true), (false, true));
        // Single-file fast path avoids walking disk.
        assert_eq!(scan_sysroot_externs(&root, "fn main() {}", false, true, true), (false, false));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn keyword_prefilter_rejects_substrings_and_stream_matches_full_walk() {
        assert!(!has_mod_or_include_keyword("fn mode(module: usize, modify: bool, included: &str) {}"));
        assert!(!has_mod_or_include_keyword("let include_str_helper = 1; let my_mod = 2;"));
        assert!(has_mod_or_include_keyword("pub mod foo;"));
        assert!(has_mod_or_include_keyword("const X: &str = include_str ! (\"a.txt\");"));
        assert!(has_mod_or_include_keyword("include!(\"gen.rs\");"));
        assert!(has_mod_or_include_keyword("const B: &[u8] = include_bytes!(\"b.bin\");"));

        let d = std::env::temp_dir().join(format!("concorde-modwalk-stream-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("sub")).unwrap();
        let root_src = "mod sub;\nconst S: &str = include_str!(\"a.txt\");\n";
        std::fs::write(d.join("lib.rs"), root_src).unwrap();
        std::fs::write(d.join("a.txt"), "hello").unwrap();
        std::fs::write(d.join("sub.rs"), "pub const K: &str = env!(\"MY_KEY\");\n").unwrap();
        let mut visited = Vec::new();
        let (files, data) = walk_crate_stream(&d.join("lib.rs"), root_src, false, |p, text| {
            visited.push((p.to_path_buf(), text.to_string()));
        });
        assert_eq!(rel_sorted(&d, files.iter()), ["lib.rs", "sub.rs"]);
        assert_eq!(rel_sorted(&d, data.iter()), ["a.txt"]);
        assert_eq!(visited.len(), 2);
        assert!(visited.iter().any(|(_, t)| t.contains("MY_KEY")));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn wave_parallel_walk_matches_serial_stream_on_large_crate() {
        let d = std::env::temp_dir().join(format!("concorde-modwalk-par-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let mut root_src = String::new();
        for i in 0..16 {
            root_src.push_str(&format!("mod m{i};\n"));
            let body = if i % 4 == 0 {
                format!("const K{i}: &str = env!(\"ENV_{i}\");\nconst D{i}: &str = include_str!(\"d{i}.txt\");\n")
            } else {
                format!("pub fn f{i}() -> usize {{ {i} }}\n")
            };
            std::fs::write(d.join(format!("m{i}.rs")), body).unwrap();
            if i % 4 == 0 {
                std::fs::write(d.join(format!("d{i}.txt")), format!("data{i}")).unwrap();
            }
        }
        std::fs::write(d.join("lib.rs"), &root_src).unwrap();
        let root = d.join("lib.rs");

        let mut ser_env = Vec::new();
        let (ser_files, ser_data) = walk_crate_stream(&root, &root_src, false, |_, text| {
            crate::libs::scan_env_macros(text, &mut ser_env);
        });
        let (par_files, par_data, par_envs) = walk_crate_stream_par(&root, &root_src, false, |_, text| {
            let mut v = Vec::new();
            crate::libs::scan_env_macros(text, &mut v);
            v
        });
        let mut merged_env = Vec::new();
        for v in par_envs {
            for k in v {
                if !merged_env.contains(&k) {
                    merged_env.push(k);
                }
            }
        }
        assert_eq!(par_files, ser_files);
        assert_eq!(par_data, ser_data);
        assert_eq!(merged_env, ser_env);
        assert_eq!(merged_env, vec!["ENV_0", "ENV_4", "ENV_8", "ENV_12"]);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn raw_ident_mod_decl_walks_child_file_like_flume_async() {
        let d = std::env::temp_dir().join(format!("concorde-modwalk-raw-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let lib_rs = d.join("lib.rs");
        let async_rs = d.join("async.rs");
        std::fs::write(&lib_rs, "pub mod r#async;\nconst S: &str = r#\"raw string\"#;\n").unwrap();
        std::fs::write(&async_rs, "use futures_core::Stream;\npub fn f() {}\n").unwrap();
        let files = crate_files(&lib_rs);
        assert_eq!(files.len(), 2, "expected lib.rs + async.rs, got: {:?}", files.iter().map(|f| &f.0).collect::<Vec<_>>());
        assert!(files.iter().any(|(_, t)| t.contains("futures_core")));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn cfg_attr_path_mod_decl_walks_all_targets_like_tempfile() {
        let d = std::env::temp_dir().join(format!("concorde-modwalk-cfgattr-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let imp = d.join("imp");
        std::fs::create_dir_all(&imp).unwrap();
        let lib_rs = d.join("lib.rs");
        std::fs::write(&lib_rs, "mod imp;\n").unwrap();
        std::fs::write(
            imp.join("mod.rs"),
            concat!(
                "#[cfg_attr(any(unix, target_os = \"redox\", target_os = \"wasi\"), path = \"unix.rs\")]\n",
                "#[cfg_attr(windows, path = \"windows.rs\")]\n",
                "#[cfg_attr(unix, allow(dead_code), cfg_attr(target_os = \"macos\", path = \"mac.rs\"))]\n",
                "mod platform;\n",
            ),
        )
        .unwrap();
        std::fs::write(imp.join("unix.rs"), "use rustix::fs;\npub fn f() {}\n").unwrap();
        std::fs::write(imp.join("windows.rs"), "use windows_sys::Win32;\npub fn f() {}\n").unwrap();
        std::fs::write(imp.join("mac.rs"), "pub fn m() {}\n").unwrap();

        let files = crate_files(&lib_rs);
        let names: Vec<String> = files
            .iter()
            .filter_map(|(p, _)| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            .collect();
        assert!(names.iter().any(|n| n == "unix.rs"), "missing unix.rs: {names:?}");
        assert!(names.iter().any(|n| n == "windows.rs"), "missing windows.rs: {names:?}");
        assert!(names.iter().any(|n| n == "mac.rs"), "missing mac.rs: {names:?}");
        assert!(files.iter().any(|(_, t)| t.contains("rustix")));
        let _ = std::fs::remove_dir_all(&d);
    }
}
