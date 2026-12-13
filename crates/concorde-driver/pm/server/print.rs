//! `TokenStream`'s `Display`: rustc's `pprust::tts_to_string` (`print_tts`, `space_between`, `print_mac_common` for
//! groups) on rustc's pretty printer (`rustc_ast_pretty::pp`, Oppen's algorithm: boxes that break consistently or
//! not, lines of 78 columns), so long streams break where rustc's break.

use super::tokens::*;
use std::collections::VecDeque;

const MARGIN: isize = 78;
const MIN_SPACE: isize = 60;
const INFINITY: isize = 0xffff;
const INDENT: isize = 4;

#[derive(Clone, PartialEq)]
enum Token {
    Str(String),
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

/// rustc's `pp::Printer`.
struct Printer {
    out: String,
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
    fn new() -> Printer {
        Printer {
            out: String::new(),
            space: MARGIN,
            buf: VecDeque::new(),
            first: 0,
            left_total: 0,
            right_total: 0,
            scan: VecDeque::new(),
            stack: vec![],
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

    fn word(&mut self, s: String) {
        if self.scan.is_empty() {
            self.print_string(&s);
        } else {
            let n = s.len() as isize;
            self.push(Token::Str(s), n);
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
            match &e.token {
                Token::Str(s) => {
                    self.left_total += s.len() as isize;
                    self.print_string(s);
                }
                Token::Break(off, blank) => {
                    self.left_total += *blank;
                    self.print_break(*off, *blank, e.size);
                }
                Token::Begin(off, c) => self.print_begin(*off, *c, e.size),
                Token::End => self.print_end(),
            }
            self.last_printed = Some(e.token);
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

    fn print_string(&mut self, s: &str) {
        for _ in 0..self.pending.max(0) {
            self.out.push(' ');
        }
        self.pending = 0;
        self.out.push_str(s);
        self.space -= s.len() as isize;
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

pub fn lit_text(kind: u8, hashes: u8, sym: &str, suffix: Option<&str>) -> String {
    let h = "#".repeat(hashes as usize);
    let mut s = match kind {
        lit::BYTE => format!("b'{sym}'"),
        lit::CHAR => format!("'{sym}'"),
        lit::STR => format!("\"{sym}\""),
        lit::STR_RAW => format!("r{h}\"{sym}\"{h}"),
        lit::BYTE_STR => format!("b\"{sym}\""),
        lit::BYTE_STR_RAW => format!("br{h}\"{sym}\"{h}"),
        lit::C_STR => format!("c\"{sym}\""),
        lit::C_STR_RAW => format!("cr{h}\"{sym}\"{h}"),
        _ => sym.to_string(),
    };
    if let Some(x) = suffix {
        s.push_str(x);
    }
    s
}

pub fn tok_text(t: &Tok) -> String {
    match t {
        Tok::Ident { sym, raw } => {
            if *raw {
                format!("r#{sym}")
            } else {
                sym.to_string()
            }
        }
        Tok::Lifetime { name, raw } => {
            if *raw {
                format!("'r#{name}")
            } else {
                format!("'{name}")
            }
        }
        Tok::Lit { kind, hashes, sym, suffix } => lit_text(*kind, *hashes, sym, suffix.as_deref()),
        Tok::Op(s) => s.as_str().to_string(),
        Tok::Doc { inner, block, text } => match (*block, *inner) {
            (false, false) => format!("///{text}"),
            (false, true) => format!("//!{text}"),
            (true, false) => format!("/**{text}*/"),
            (true, true) => format!("/*!{text}*/"),
        },
    }
}

/// The text of `ts`.
pub fn to_string(ts: &[Tree]) -> String {
    let mut p = Printer::new();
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
            p.word(tok_text(tok));
            if let Tok::Doc { .. } = tok {
                p.hardbreak();
            }
            *spacing
        }
        Tree::Group { delim, open_spacing, close_spacing, stream, .. } => {
            let empty = stream.is_empty();
            if *delim == BRACE {
                p.begin(INDENT, true);
                p.word("{".into());
                if *open_spacing == ALONE && !empty {
                    p.brk(1, 0);
                }
                p.begin(0, false);
                print_tts(p, stream);
                p.end();
                if !empty {
                    p.break_offset_if_not_bol(1, -INDENT);
                }
                p.word("}".into());
                p.end();
            } else {
                let (o, c) = match *delim {
                    PAREN => ("(", ")"),
                    BRACKET => ("[", "]"),
                    _ => ("", ""),
                };
                p.word(o.into());
                p.begin(0, false);
                print_tts(p, stream);
                p.end();
                p.word(c.into());
            }
            *close_spacing
        }
    }
}
