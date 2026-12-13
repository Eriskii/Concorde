//! rustc's pretty printer (`rustc_ast_pretty::pp`, Oppen's algorithm): `stringify!` prints its token trees through it
//! (`print::tts_to_string`), so a line longer than `MARGIN` columns breaks at a space as rustc's does. Only what the
//! token-tree printer uses is here: words, breaks, consistent and inconsistent boxes with block indentation.

use std::collections::VecDeque;

const SIZE_INFINITY: isize = 0xffff;
const MARGIN: isize = 78;
const MIN_SPACE: isize = 60;
pub const INDENT_UNIT: isize = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Breaks {
    Consistent,
    Inconsistent,
}

#[derive(Clone, Copy)]
struct BreakToken {
    offset: isize,
    blank_space: isize,
}

#[derive(Clone, Copy)]
struct BeginToken {
    offset: isize,
    breaks: Breaks,
}

#[derive(Clone)]
enum Token {
    String(String),
    Break(BreakToken),
    Begin(BeginToken),
    End,
}

#[derive(Clone, Copy)]
enum PrintFrame {
    Fits,
    Broken { indent: usize, breaks: Breaks },
}

struct BufEntry {
    token: Token,
    size: isize,
}

/// A queue whose entries keep their index (rustc's `RingBuffer`).
#[derive(Default)]
struct Ring {
    data: VecDeque<BufEntry>,
    offset: usize,
}

impl Ring {
    fn push(&mut self, e: BufEntry) -> usize {
        let i = self.offset + self.data.len();
        self.data.push_back(e);
        i
    }
    fn at(&mut self, i: usize) -> &mut BufEntry {
        &mut self.data[i - self.offset]
    }
    fn pop_first(&mut self) -> Option<BufEntry> {
        let e = self.data.pop_front()?;
        self.offset += 1;
        Some(e)
    }
}

pub struct Printer {
    out: String,
    space: isize,
    buf: Ring,
    left_total: isize,
    right_total: isize,
    scan_stack: VecDeque<usize>,
    print_stack: Vec<PrintFrame>,
    indent: usize,
    pending_indentation: isize,
    /// Whether anything was scanned or printed (rustc's `last_token().is_some()`; the token-tree printer makes no hard
    /// breaks, so this is "not at the beginning of a line").
    any: bool,
}

impl Default for Printer {
    fn default() -> Self {
        Printer {
            out: String::new(),
            space: MARGIN,
            buf: Ring::default(),
            left_total: 0,
            right_total: 0,
            scan_stack: VecDeque::new(),
            print_stack: vec![],
            indent: 0,
            pending_indentation: 0,
            any: false,
        }
    }
}

impl Printer {
    pub fn eof(mut self) -> String {
        if !self.scan_stack.is_empty() {
            self.check_stack(0);
            self.advance_left();
        }
        self.out
    }

    fn scan_begin(&mut self, token: BeginToken) {
        self.any = true;
        if self.scan_stack.is_empty() {
            self.left_total = 1;
            self.right_total = 1;
            self.buf.data.clear();
        }
        let right = self.buf.push(BufEntry { token: Token::Begin(token), size: -self.right_total });
        self.scan_stack.push_back(right);
    }

    fn scan_end(&mut self) {
        self.any = true;
        if self.scan_stack.is_empty() {
            self.print_end();
        } else {
            let right = self.buf.push(BufEntry { token: Token::End, size: -1 });
            self.scan_stack.push_back(right);
        }
    }

    fn scan_break(&mut self, token: BreakToken) {
        self.any = true;
        if self.scan_stack.is_empty() {
            self.left_total = 1;
            self.right_total = 1;
            self.buf.data.clear();
        } else {
            self.check_stack(0);
        }
        let right = self.buf.push(BufEntry { token: Token::Break(token), size: -self.right_total });
        self.scan_stack.push_back(right);
        self.right_total += token.blank_space;
    }

    fn scan_string(&mut self, s: String) {
        self.any = true;
        if self.scan_stack.is_empty() {
            self.print_string(&s);
        } else {
            let len = s.len() as isize;
            self.buf.push(BufEntry { token: Token::String(s), size: len });
            self.right_total += len;
            self.check_stream();
        }
    }

    fn check_stream(&mut self) {
        while self.right_total - self.left_total > self.space {
            if self.scan_stack.front().copied() == Some(self.buf.offset) {
                self.scan_stack.pop_front();
                if let Some(f) = self.buf.data.front_mut() {
                    f.size = SIZE_INFINITY;
                }
            }
            self.advance_left();
            if self.buf.data.is_empty() {
                break;
            }
        }
    }

    fn advance_left(&mut self) {
        while self.buf.data.front().is_some_and(|f| f.size >= 0) {
            let Some(left) = self.buf.pop_first() else { break };
            match left.token {
                Token::String(s) => {
                    self.left_total += s.len() as isize;
                    self.print_string(&s);
                }
                Token::Break(b) => {
                    self.left_total += b.blank_space;
                    self.print_break(b, left.size);
                }
                Token::Begin(b) => self.print_begin(b, left.size),
                Token::End => self.print_end(),
            }
            if self.buf.data.is_empty() {
                break;
            }
        }
    }

    fn check_stack(&mut self, mut depth: usize) {
        while let Some(&index) = self.scan_stack.back() {
            let right_total = self.right_total;
            let entry = self.buf.at(index);
            match entry.token {
                Token::Begin(_) => {
                    if depth == 0 {
                        break;
                    }
                    self.scan_stack.pop_back();
                    entry.size += right_total;
                    depth -= 1;
                }
                Token::End => {
                    self.scan_stack.pop_back();
                    entry.size = 1;
                    depth += 1;
                }
                _ => {
                    self.scan_stack.pop_back();
                    entry.size += right_total;
                    if depth == 0 {
                        break;
                    }
                }
            }
        }
    }

    fn top(&self) -> PrintFrame {
        self.print_stack.last().copied().unwrap_or(PrintFrame::Broken { indent: 0, breaks: Breaks::Inconsistent })
    }

    fn print_begin(&mut self, token: BeginToken, size: isize) {
        if size > self.space {
            self.print_stack.push(PrintFrame::Broken { indent: self.indent, breaks: token.breaks });
            self.indent = (self.indent as isize + token.offset).max(0) as usize;
        } else {
            self.print_stack.push(PrintFrame::Fits);
        }
    }

    fn print_end(&mut self) {
        if let Some(PrintFrame::Broken { indent, .. }) = self.print_stack.pop() {
            self.indent = indent;
        }
    }

    fn print_break(&mut self, token: BreakToken, size: isize) {
        let fits = match self.top() {
            PrintFrame::Fits => true,
            PrintFrame::Broken { breaks: Breaks::Consistent, .. } => false,
            PrintFrame::Broken { breaks: Breaks::Inconsistent, .. } => size <= self.space,
        };
        if fits {
            self.pending_indentation += token.blank_space;
            self.space -= token.blank_space;
        } else {
            self.out.push('\n');
            let indent = self.indent as isize + token.offset;
            self.pending_indentation = indent;
            self.space = (MARGIN - indent).max(MIN_SPACE);
        }
    }

    fn print_string(&mut self, s: &str) {
        for _ in 0..self.pending_indentation.max(0) {
            self.out.push(' ');
        }
        self.pending_indentation = 0;
        self.out.push_str(s);
        self.space -= s.len() as isize;
    }

    /// An inconsistent-breaking box (`ibox`).
    pub fn ibox(&mut self, indent: isize) {
        self.scan_begin(BeginToken { offset: indent, breaks: Breaks::Inconsistent });
    }

    /// A consistent-breaking box (`cbox`).
    pub fn cbox(&mut self, indent: isize) {
        self.scan_begin(BeginToken { offset: indent, breaks: Breaks::Consistent });
    }

    pub fn end(&mut self) {
        self.scan_end();
    }

    pub fn word(&mut self, s: String) {
        self.scan_string(s);
    }

    pub fn break_offset(&mut self, n: usize, off: isize) {
        self.scan_break(BreakToken { offset: off, blank_space: n as isize });
    }

    pub fn space(&mut self) {
        self.break_offset(1, 0);
    }

    /// `break_offset_if_not_bol`: a break unless nothing was printed yet (no hard breaks are ever made here).
    pub fn break_offset_if_not_bol(&mut self, n: usize, off: isize) {
        if self.any {
            self.break_offset(n, off);
        }
    }
}
