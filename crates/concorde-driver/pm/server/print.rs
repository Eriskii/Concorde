//! `TokenStream`'s `Display`: rustc's `pprust::tts_to_string` (`print_tts`, `space_between`, `print_mac_common` for
//! groups) on rustc's pretty printer (`rustc_ast_pretty::pp`, Oppen's algorithm: boxes that break consistently or
//! not, lines of 78 columns), so long streams break where rustc's break.
//!
//! Zero per-token heap allocations: tokens are formatted directly into `out` (when the scan queue is empty) or into
//! a single flat reusable `words` staging buffer indexed by `Copy` byte ranges `Token::Str(u32, u32)`.

use super::tokens::*;
use std::collections::VecDeque;

const MARGIN: isize = 78;
const MIN_SPACE: isize = 60;
const INFINITY: isize = 0xffff;
const INDENT: isize = 4;

#[derive(Clone, Copy, PartialEq)]
enum Token {
    /// Byte range `lo..hi` inside `Printer::words`.
    Str(u32, u32),
    /// offset, blank space
    Break(isize, isize),
    /// indent offset, consistent
    Begin(isize, bool),
    End,
}

#[derive(Clone, Copy)]
enum Frame {
    Fits,
    Broken(usize, bool),
}

struct Entry {
    token: Token,
    size: isize,
}

fn push_spaces(dst: &mut String, n: isize) {
    if n <= 0 {
        return;
    }
    const SPACES: &str = "                                ";
    let mut rem = n as usize;
    while rem > 0 {
        let take = rem.min(SPACES.len());
        dst.push_str(&SPACES[..take]);
        rem -= take;
    }
}

fn push_hashes(dst: &mut String, hashes: u8) {
    if hashes == 0 {
        return;
    }
    const HASHES: &str = "################";
    let mut rem = hashes as usize;
    while rem > 0 {
        let take = rem.min(HASHES.len());
        dst.push_str(&HASHES[..take]);
        rem -= take;
    }
}

/// Estimates the rendered byte length of `ts` (`ts.len() * 6` plus nested groups up to depth 4) to pre-size `out`.
fn estimate_cap(ts: &[Tree], depth: u8) -> usize {
    let mut n = ts.len().saturating_mul(6);
    if depth < 4 {
        for t in ts {
            if let Tree::Group { stream, .. } = t {
                n = n.saturating_add(estimate_cap(stream, depth + 1));
            }
        }
    }
    n
}

/// rustc's `pp::Printer`.
struct Printer {
    out: String,
    words: String,
    space: isize,
    buf: VecDeque<Entry>,
    /// Index of `buf`'s first entry since the start.
    first: usize,
    left_total: isize,
    right_total: isize,
    scan: VecDeque<usize>,
    stack: Vec<Frame>,
    indent: usize,
    pending: isize,
    last_printed: Option<Token>,
}

impl Printer {
    fn new(cap: usize) -> Printer {
        Printer {
            out: String::with_capacity(cap),
            words: String::with_capacity(cap.min(1024)),
            space: MARGIN,
            buf: VecDeque::with_capacity(32),
            first: 0,
            left_total: 0,
            right_total: 0,
            scan: VecDeque::with_capacity(16),
            stack: Vec::with_capacity(8),
            indent: 0,
            pending: 0,
            last_printed: None,
        }
    }

    fn push(&mut self, token: Token, size: isize) -> usize {
        self.buf.push_back(Entry { token, size });
        self.first + self.buf.len() - 1
    }

    fn clear(&mut self) {
        self.first += self.buf.len();
        self.buf.clear();
        self.words.clear();
    }

    fn at(&mut self, i: usize) -> &mut Entry {
        let k = i - self.first;
        &mut self.buf[k]
    }

    fn eof(mut self) -> String {
        if !self.scan.is_empty() {
            self.check_stack(0);
            self.advance_left();
        }
        self.out
    }

    fn begin(&mut self, offset: isize, consistent: bool) {
        if self.scan.is_empty() {
            self.left_total = 1;
            self.right_total = 1;
            self.clear();
        }
        let r = self.right_total;
        let i = self.push(Token::Begin(offset, consistent), -r);
        self.scan.push_back(i);
    }

    fn end(&mut self) {
        if self.scan.is_empty() {
            self.print_end();
        } else {
            let i = self.push(Token::End, -1);
            self.scan.push_back(i);
        }
    }

    fn brk(&mut self, blank: isize, offset: isize) {
        if self.scan.is_empty() {
            self.left_total = 1;
            self.right_total = 1;
            self.clear();
        } else {
            self.check_stack(0);
        }
        let r = self.right_total;
        let i = self.push(Token::Break(offset, blank), -r);
        self.scan.push_back(i);
        self.right_total += blank;
    }

    fn word_str(&mut self, s: &str) {
        if self.scan.is_empty() {
            push_spaces(&mut self.out, self.pending);
            self.pending = 0;
            self.out.push_str(s);
            self.space -= s.len() as isize;
        } else {
            let lo = self.words.len();
            self.words.push_str(s);
            let hi = self.words.len();
            let n = (hi - lo) as isize;
            self.push(Token::Str(lo as u32, hi as u32), n);
            self.right_total += n;
            self.check_stream();
        }
    }

    fn word_tok(&mut self, tok: &Tok) {
        if self.scan.is_empty() {
            push_spaces(&mut self.out, self.pending);
            self.pending = 0;
            let before = self.out.len();
            write_tok(&mut self.out, tok);
            self.space -= (self.out.len() - before) as isize;
        } else {
            let lo = self.words.len();
            write_tok(&mut self.words, tok);
            let hi = self.words.len();
            let n = (hi - lo) as isize;
            self.push(Token::Str(lo as u32, hi as u32), n);
            self.right_total += n;
            self.check_stream();
        }
    }

    fn check_stream(&mut self) {
        while self.right_total - self.left_total > self.space {
            if self.scan.front().copied() == Some(self.first) {
                self.scan.pop_front();
                self.buf[0].size = INFINITY;
            }
            self.advance_left();
            if self.buf.is_empty() {
                break;
            }
        }
    }

    fn advance_left(&mut self) {
        while self.buf.front().is_some_and(|e| e.size >= 0) {
            let e = self.buf.pop_front().unwrap();
            self.first += 1;
            match e.token {
                Token::Str(lo, hi) => {
                    let n = (hi - lo) as isize;
                    self.left_total += n;
                    self.print_word_range(lo as usize, hi as usize);
                }
                Token::Break(off, blank) => {
                    self.left_total += blank;
                    self.print_break(off, blank, e.size);
                }
                Token::Begin(off, c) => self.print_begin(off, c, e.size),
                Token::End => self.print_end(),
            }
            self.last_printed = Some(e.token);
        }
        if self.buf.is_empty() {
            self.words.clear();
        }
    }

    fn check_stack(&mut self, mut depth: usize) {
        while let Some(&i) = self.scan.back() {
            let r = self.right_total;
            let e = self.at(i);
            match e.token {
                Token::Begin(..) => {
                    if depth == 0 {
                        break;
                    }
                    self.scan.pop_back();
                    self.at(i).size += r;
                    depth -= 1;
                }
                Token::End => {
                    self.scan.pop_back();
                    self.at(i).size = 1;
                    depth += 1;
                }
                _ => {
                    self.scan.pop_back();
                    self.at(i).size += r;
                    if depth == 0 {
                        break;
                    }
                }
            }
        }
    }

    fn top(&self) -> Frame {
        self.stack.last().copied().unwrap_or(Frame::Broken(0, false))
    }

    fn print_begin(&mut self, offset: isize, consistent: bool, size: isize) {
        if size > self.space {
            self.stack.push(Frame::Broken(self.indent, consistent));
            self.indent = (self.indent as isize + offset).max(0) as usize;
        } else {
            self.stack.push(Frame::Fits);
        }
    }

    fn print_end(&mut self) {
        if let Some(Frame::Broken(indent, _)) = self.stack.pop() {
            self.indent = indent;
        }
    }

    fn print_break(&mut self, offset: isize, blank: isize, size: isize) {
        let fits = match self.top() {
            Frame::Fits => true,
            Frame::Broken(_, true) => false,
            Frame::Broken(_, false) => size <= self.space,
        };
        if fits {
            self.pending += blank;
            self.space -= blank;
        } else {
            self.out.push('\n');
            let indent = self.indent as isize + offset;
            self.pending = indent;
            self.space = (MARGIN - indent).max(MIN_SPACE);
        }
    }

    fn print_word_range(&mut self, lo: usize, hi: usize) {
        push_spaces(&mut self.out, self.pending);
        self.pending = 0;
        self.out.push_str(&self.words[lo..hi]);
        self.space -= (hi - lo) as isize;
    }

    fn hardbreak(&mut self) {
        self.brk(INFINITY, 0);
    }

    fn last_token(&self) -> Option<&Token> {
        self.buf.back().map(|e| &e.token).or(self.last_printed.as_ref())
    }

    /// `break_offset_if_not_bol`.
    fn break_offset_if_not_bol(&mut self, n: isize, off: isize) {
        let bol = match self.last_token() {
            Some(t) => *t == Token::Break(0, INFINITY),
            None => true,
        };
        if !bol {
            self.brk(n, off);
        } else if off != 0 {
            if let Some(e) = self.buf.back_mut() {
                if e.token == Token::Break(0, INFINITY) {
                    e.token = Token::Break(off, INFINITY);
                }
            }
        }
    }
}

/// Keywords of the 2021 edition and the reserved words (`Ident::is_reserved`).
fn is_reserved(s: &str) -> bool {
    matches!(
        s,
        "_" | "as"
            | "break"
            | "const"
            | "continue"
            | "crate"
            | "else"
            | "enum"
            | "extern"
            | "false"
            | "fn"
            | "for"
            | "if"
            | "impl"
            | "in"
            | "let"
            | "loop"
            | "match"
            | "mod"
            | "move"
            | "mut"
            | "pub"
            | "ref"
            | "return"
            | "self"
            | "Self"
            | "static"
            | "struct"
            | "super"
            | "trait"
            | "true"
            | "type"
            | "unsafe"
            | "use"
            | "where"
            | "while"
            | "abstract"
            | "become"
            | "box"
            | "do"
            | "final"
            | "macro"
            | "override"
            | "priv"
            | "typeof"
            | "unsized"
            | "virtual"
            | "yield"
            | "async"
            | "await"
            | "dyn"
            | "try"
            | "$crate"
    )
}

fn is_punct(t: &Tree) -> bool {
    matches!(t, Tree::Token(Tok::Op(_), _, _))
}

fn op_is(t: &Tree, c: u8) -> bool {
    matches!(t, Tree::Token(Tok::Op(o), _, _) if o.is(c))
}

/// rustc's `space_between`: whether two adjacent trees are printed with a space (when the first is `Alone`).
fn space_between(a: &Tree, b: &Tree) -> bool {
    if let Tree::Token(Tok::Doc { block: false, .. }, _, _) = a {
        return false;
    }
    if op_is(a, b'.') && !is_punct(b) {
        return false;
    }
    if op_is(a, b'$') {
        if let Tree::Token(Tok::Ident { .. }, _, _) = b {
            return false;
        }
    }
    if (op_is(b, b',') || op_is(b, b';') || op_is(b, b'.')) && !is_punct(a) {
        return false;
    }
    if let (Tree::Token(Tok::Ident { sym, raw }, _, _), Tree::Group { delim: PAREN, .. }) = (a, b) {
        if !is_reserved(sym) || matches!(sym.as_str(), "fn" | "Self" | "pub") || *raw {
            return false;
        }
    }
    // IDENT + `!`: `println!()`, but `if !x` keeps its space.
    if let Tree::Token(Tok::Ident { sym, raw }, _, _) = a {
        if op_is(b, b'!') && (!is_reserved(sym) || *raw) {
            return false;
        }
    }
    if op_is(a, b'#') {
        if let Tree::Group { delim: BRACKET, .. } = b {
            return false;
        }
    }
    true
}

/// Appends a literal's source spelling directly into `dst` without intermediate allocations.
fn write_lit(dst: &mut String, kind: u8, hashes: u8, sym: &str, suffix: Option<&str>) {
    match kind {
        lit::BYTE => {
            dst.push_str("b'");
            dst.push_str(sym);
            dst.push('\'');
        }
        lit::CHAR => {
            dst.push('\'');
            dst.push_str(sym);
            dst.push('\'');
        }
        lit::STR => {
            dst.push('"');
            dst.push_str(sym);
            dst.push('"');
        }
        lit::STR_RAW => {
            dst.push('r');
            push_hashes(dst, hashes);
            dst.push('"');
            dst.push_str(sym);
            dst.push('"');
            push_hashes(dst, hashes);
        }
        lit::BYTE_STR => {
            dst.push_str("b\"");
            dst.push_str(sym);
            dst.push('"');
        }
        lit::BYTE_STR_RAW => {
            dst.push_str("br");
            push_hashes(dst, hashes);
            dst.push('"');
            dst.push_str(sym);
            dst.push('"');
            push_hashes(dst, hashes);
        }
        lit::C_STR => {
            dst.push_str("c\"");
            dst.push_str(sym);
            dst.push('"');
        }
        lit::C_STR_RAW => {
            dst.push_str("cr");
            push_hashes(dst, hashes);
            dst.push('"');
            dst.push_str(sym);
            dst.push('"');
            push_hashes(dst, hashes);
        }
        _ => dst.push_str(sym),
    }
    if let Some(x) = suffix {
        dst.push_str(x);
    }
}

/// Appends `t`'s source spelling directly into `dst` without intermediate allocations.
fn write_tok(dst: &mut String, t: &Tok) {
    match t {
        Tok::Ident { sym, raw } => {
            if *raw {
                dst.push_str("r#");
            }
            dst.push_str(sym);
        }
        Tok::Lifetime { name, raw } => {
            dst.push('\'');
            if *raw {
                dst.push_str("r#");
            }
            dst.push_str(name);
        }
        Tok::Lit { kind, hashes, sym, suffix } => write_lit(dst, *kind, *hashes, sym, suffix.as_deref()),
        Tok::Op(s) => dst.push_str(s.as_str()),
        Tok::Doc { inner, block, text } => match (*block, *inner) {
            (false, false) => {
                dst.push_str("///");
                dst.push_str(text);
            }
            (false, true) => {
                dst.push_str("//!");
                dst.push_str(text);
            }
            (true, false) => {
                dst.push_str("/**");
                dst.push_str(text);
                dst.push_str("*/");
            }
            (true, true) => {
                dst.push_str("/*!");
                dst.push_str(text);
                dst.push_str("*/");
            }
        },
    }
}

/// The text of `ts`.
pub fn to_string(ts: &[Tree]) -> String {
    if ts.is_empty() {
        return String::new();
    }
    if ts.len() == 1 {
        if let Tree::Token(tok, _, _) = &ts[0] {
            if !matches!(tok, Tok::Doc { .. }) {
                let mut out = String::with_capacity(16);
                write_tok(&mut out, tok);
                return out;
            }
        }
    }
    let mut p = Printer::new(estimate_cap(ts, 0));
    print_tts(&mut p, ts);
    p.eof()
}

fn print_tts(p: &mut Printer, ts: &[Tree]) {
    for (i, t) in ts.iter().enumerate() {
        let spacing = print_tt(p, t);
        if let Some(next) = ts.get(i + 1) {
            if spacing == ALONE && space_between(t, next) {
                p.brk(1, 0);
            }
        }
    }
}

fn print_tt(p: &mut Printer, t: &Tree) -> u8 {
    match t {
        Tree::Token(tok, spacing, _) => {
            p.word_tok(tok);
            if let Tok::Doc { .. } = tok {
                p.hardbreak();
            }
            *spacing
        }
        Tree::Group { delim, open_spacing, close_spacing, stream, .. } => {
            let empty = stream.is_empty();
            if *delim == BRACE {
                p.begin(INDENT, true);
                p.word_str("{");
                if *open_spacing == ALONE && !empty {
                    p.brk(1, 0);
                }
                p.begin(0, false);
                print_tts(p, stream);
                p.end();
                if !empty {
                    p.break_offset_if_not_bol(1, -INDENT);
                }
                p.word_str("}");
                p.end();
            } else {
                let (o, c) = match *delim {
                    PAREN => ("(", ")"),
                    BRACKET => ("[", "]"),
                    _ => ("", ""),
                };
                p.word_str(o);
                p.begin(0, false);
                print_tts(p, stream);
                p.end();
                p.word_str(c);
            }
            *close_spacing
        }
    }
}
