//! TEMPORARY scaffolding: contract-format token buffers built from `proc-macro2` output, standing in for the GPU
//! lexer (concorde-lex) until it lands. Delete once concorde-lex produces the same buffers. Not a compiler stage: it only
//! feeds tests, benchmarks and the oracle.

use concorde_lex::{TokenFlags, TokenKind, sym};
use proc_macro2::{Delimiter, Spacing, TokenStream, TokenTree};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::str::FromStr;

#[derive(Default, Clone)]
pub struct Toks {
    pub kind: Vec<u8>,
    pub flags: Vec<u8>,
    pub lo: Vec<u32>,
    pub hi: Vec<u32>,
    pub aux: Vec<u32>,
}

/// All files of a crate: shared source buffer, file boundaries, tokens in the contract format, symbol texts.
pub struct Corpus {
    pub src: Vec<u8>,
    pub file_start: Vec<u32>,
    pub files: Vec<PathBuf>,
    pub toks: Toks,
    /// Text of every symbol id (pre-seeded first, then by rank of first occurrence).
    pub syms: Vec<String>,
    /// Files proc-macro2 could not tokenize (not part of the corpus).
    pub lex_rejected: Vec<PathBuf>,
}

struct RawTok {
    kind: TokenKind,
    flags: u8,
    lo: u32,
    hi: u32,
    /// Text range (file-relative) used for the symbol of idents, lifetimes and literal suffixes.
    sym: Option<(u32, u32)>,
    ch: u8,
}

fn span_range(s: proc_macro2::Span) -> (u32, u32) {
    let r = s.byte_range();
    (r.start as u32, r.end as u32)
}

/// Splits a literal's source text into its kind and the byte offset where its suffix starts.
pub fn classify_literal(t: &str) -> (TokenKind, usize) {
    let b = t.as_bytes();
    let str_end = |from: usize, hashes: bool| -> usize {
        if hashes {
            let h = b[from..].iter().take_while(|&&c| c == b'#').count();
            let close = format!("\"{}", "#".repeat(h));
            t.rfind(&close).map_or(t.len(), |p| p + close.len())
        } else {
            t.rfind('"').map_or(t.len(), |p| p + 1)
        }
    };
    match b[0] {
        b'\'' => (TokenKind::LitChar, t.rfind('\'').map_or(t.len(), |p| p + 1)),
        b'"' => (TokenKind::LitStr, str_end(0, false)),
        b'r' => (TokenKind::LitRawStr, str_end(1, true)),
        b'b' if b[1] == b'\'' => (TokenKind::LitByte, t.rfind('\'').map_or(t.len(), |p| p + 1)),
        b'b' if b[1] == b'"' => (TokenKind::LitByteStr, str_end(1, false)),
        b'b' => (TokenKind::LitRawByteStr, str_end(2, true)),
        b'c' if b[1] == b'"' => (TokenKind::LitCStr, str_end(1, false)),
        b'c' => (TokenKind::LitRawCStr, str_end(2, true)),
        _ => {
            let radix_prefix = b.len() > 1 && b[0] == b'0' && matches!(b[1], b'x' | b'o' | b'b');
            let mut i = if radix_prefix { 2 } else { 0 };
            let mut float = false;
            if radix_prefix {
                let hex = b[1] == b'x';
                while i < b.len()
                    && (b[i] == b'_' || (hex && b[i].is_ascii_hexdigit()) || (!hex && b[i].is_ascii_digit()))
                {
                    i += 1;
                }
                return (TokenKind::LitInt, i);
            }
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'_') {
                i += 1;
            }
            if i < b.len() && b[i] == b'.' {
                float = true;
                i += 1;
                while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'_') {
                    i += 1;
                }
            }
            if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
                let mut j = i + 1;
                if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
                    j += 1;
                }
                while j < b.len() && b[j] == b'_' {
                    j += 1;
                }
                if j < b.len() && b[j].is_ascii_digit() {
                    while j < b.len() && (b[j].is_ascii_digit() || b[j] == b'_') {
                        j += 1;
                    }
                    float = true;
                    i = j;
                }
            }
            (if float { TokenKind::LitFloat } else { TokenKind::LitInt }, i)
        }
    }
}

fn walk(ts: TokenStream, text: &str, out: &mut Vec<RawTok>) {
    let mut it = ts.into_iter().peekable();
    while let Some(tt) = it.next() {
        match tt {
            TokenTree::Group(g) => {
                let (open, close) = match g.delimiter() {
                    Delimiter::Parenthesis => (TokenKind::OpenParen, TokenKind::CloseParen),
                    Delimiter::Bracket => (TokenKind::OpenBracket, TokenKind::CloseBracket),
                    Delimiter::Brace => (TokenKind::OpenBrace, TokenKind::CloseBrace),
                    Delimiter::None => {
                        walk(g.stream(), text, out);
                        continue;
                    }
                };
                let (lo, hi) = span_range(g.span_open());
                out.push(RawTok { kind: open, flags: 0, lo, hi, sym: None, ch: 0 });
                walk(g.stream(), text, out);
                let (lo, hi) = span_range(g.span_close());
                out.push(RawTok { kind: close, flags: 0, lo, hi, sym: None, ch: 0 });
            }
            TokenTree::Ident(i) => {
                let (lo, hi) = span_range(i.span());
                let raw = text[lo as usize..hi as usize].starts_with("r#");
                let slo = if raw { lo + 2 } else { lo };
                let flags = if raw { TokenFlags::RAW } else { 0 };
                out.push(RawTok { kind: TokenKind::Ident, flags, lo, hi, sym: Some((slo, hi)), ch: 0 });
            }
            TokenTree::Literal(l) => {
                let (lo, hi) = span_range(l.span());
                let t = &text[lo as usize..hi as usize];
                let (kind, suffix) = classify_literal(t);
                let sym = (suffix < t.len()).then_some((lo + suffix as u32, hi));
                out.push(RawTok { kind, flags: 0, lo, hi, sym, ch: 0 });
            }
            TokenTree::Punct(p) => {
                let (lo, hi) = span_range(p.span());
                let src = &text[lo as usize..hi as usize];
                if p.as_char() == '#' && (src.starts_with("//") || src.starts_with("/*")) {
                    // proc-macro2 turned a doc comment into `# [!] [doc = ".."]`, all with the comment's span.
                    let inner = src.starts_with("//!") || src.starts_with("/*!");
                    if inner {
                        it.next();
                    }
                    it.next();
                    let mut flags = if inner { TokenFlags::DOC_INNER } else { 0 };
                    if src.starts_with("/*") {
                        flags |= TokenFlags::DOC_BLOCK;
                    }
                    out.push(RawTok { kind: TokenKind::DocComment, flags, lo, hi, sym: None, ch: 0 });
                } else if p.as_char() == '\'' && matches!(it.peek(), Some(TokenTree::Ident(_))) {
                    let Some(TokenTree::Ident(id)) = it.next() else { unreachable!() };
                    let (ilo, ihi) = span_range(id.span());
                    let raw = text[ilo as usize..ihi as usize].starts_with("r#");
                    let flags = if raw { TokenFlags::RAW } else { 0 };
                    let slo = if raw { ilo + 2 } else { ilo };
                    out.push(RawTok { kind: TokenKind::Lifetime, flags, lo, hi: ihi, sym: Some((slo, ihi)), ch: 0 });
                } else {
                    let flags = if p.spacing() == Spacing::Joint { TokenFlags::JOINT } else { 0 };
                    out.push(RawTok { kind: TokenKind::Punct, flags, lo, hi, sym: None, ch: p.as_char() as u8 });
                }
            }
        }
    }
}

/// Number of leaf tokens (no delimiters, no doc comments) of a token stream parsed from `text`.
pub fn leaf_count(ts: TokenStream, text: &str) -> usize {
    let mut out = Vec::new();
    walk(ts, text, &mut out);
    out.iter()
        .filter(|t| {
            !matches!(t.kind, TokenKind::DocComment)
                && !((TokenKind::OpenParen as u8..=TokenKind::CloseBrace as u8).contains(&(t.kind as u8)))
        })
        .count()
}

/// Concatenated token texts of a stream parsed from `text` (no separators), doc comments dropped.
pub fn joined_text(ts: TokenStream, text: &str) -> String {
    let mut out = Vec::new();
    walk(ts, text, &mut out);
    out.iter()
        .filter(|t| !matches!(t.kind, TokenKind::DocComment))
        .map(|t| text[t.lo as usize..t.hi as usize].to_string())
        .collect()
}

/// Tokenizes one file; `None` if proc-macro2 rejects it.
fn lex_file(text: &str) -> Option<Vec<RawTok>> {
    let ts = TokenStream::from_str(text).ok()?;
    let mut out = Vec::new();
    walk(ts, text, &mut out);
    Some(out)
}

pub fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<_> = std::fs::read_dir(dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            collect_rs_files(&p, out);
        } else if p.extension().is_some_and(|e| e == "rs") {
            out.push(p);
        }
    }
}

impl Corpus {
    /// Builds a corpus from in-memory sources (file `i` is `sources[i]`).
    pub fn from_sources(sources: Vec<(PathBuf, String)>) -> Corpus {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let chunk = sources.len().div_ceil(threads).max(1);
        let lexed: Vec<Option<Vec<RawTok>>> = std::thread::scope(|s| {
            let hs: Vec<_> = sources
                .chunks(chunk)
                .map(|c| s.spawn(move || c.iter().map(|(_, t)| lex_file(t)).collect::<Vec<_>>()))
                .collect();
            hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        let mut syms: Vec<String> = sym::PRESEEDED.iter().map(|s| s.to_string()).collect();
        let mut sym_ids: HashMap<String, u32> = syms.iter().enumerate().map(|(i, s)| (s.clone(), i as u32)).collect();
        let mut intern = |s: &str| -> u32 {
            if let Some(&i) = sym_ids.get(s) {
                return i;
            }
            let i = syms.len() as u32;
            syms.push(s.to_string());
            sym_ids.insert(s.to_string(), i);
            i
        };
        let (mut src, mut file_start, mut files, mut rejected) = (Vec::new(), vec![0u32], Vec::new(), Vec::new());
        let mut toks = Toks::default();
        for ((path, text), lexed) in sources.into_iter().zip(lexed) {
            let Some(raw) = lexed else {
                rejected.push(path);
                continue;
            };
            let base = src.len() as u32;
            for t in raw {
                let aux = match t.kind {
                    TokenKind::Punct => t.ch as u32,
                    TokenKind::Ident | TokenKind::Lifetime => {
                        let (a, b) = t.sym.unwrap();
                        intern(&text[a as usize..b as usize])
                    }
                    TokenKind::DocComment | TokenKind::Error => 0,
                    k if (k as u8) >= TokenKind::OpenParen as u8 => 0,
                    _ => t.sym.map_or(concorde_lex::token::NO_SYM, |(a, b)| intern(&text[a as usize..b as usize])),
                };
                toks.kind.push(t.kind as u8);
                toks.flags.push(t.flags);
                toks.lo.push(base + t.lo);
                toks.hi.push(base + t.hi);
                toks.aux.push(aux);
            }
            src.extend_from_slice(text.as_bytes());
            file_start.push(src.len() as u32);
            files.push(path);
        }
        Corpus { src, file_start, files, toks, syms, lex_rejected: rejected }
    }

    pub fn from_files(paths: &[PathBuf]) -> Corpus {
        let sources = paths.iter().map(|p| (p.clone(), std::fs::read_to_string(p).unwrap_or_default())).collect();
        Corpus::from_sources(sources)
    }

    pub fn from_str(text: &str) -> Corpus {
        Corpus::from_sources(vec![(PathBuf::from("<mem>"), text.to_string())])
    }

    pub fn n_tokens(&self) -> usize {
        self.toks.kind.len()
    }

    pub fn n_files(&self) -> usize {
        self.files.len()
    }

    /// Source text of token `i`.
    pub fn text(&self, i: usize) -> &str {
        std::str::from_utf8(&self.src[self.toks.lo[i] as usize..self.toks.hi[i] as usize]).unwrap()
    }
}
