//! Token streams on the wire: the compiler's format (each token with its spacing and span, groups as open and close
//! tokens, operators glued) and the bridge's client trees (rustc's `FromInternal` and `ToInternal`: an operator split
//! into one `Punct` per character, a lifetime as `'` and its name, a doc comment as `#[doc = ".."]`, spans by handle).

use super::state::Server;
use super::tokens::*;
use super::wire::{R, W};
use std::rc::Rc;

pub fn put_sp(w: &mut W, s: Sp) {
    w.u32x4(s.lo, s.hi, s.ctx, s.file);
}

pub fn get_sp(r: &mut R) -> Sp {
    let [lo, hi, ctx, file] = r.u32x4();
    Sp { lo, hi, ctx, file }
}

/// A stream from the compiler.
pub fn get_stream(r: &mut R) -> Ts {
    let n = r.u32() as usize;
    let mut stack: Vec<(u8, u8, Sp, Ts)> = Vec::with_capacity(8);
    let mut cur: Ts = alloc_ts(n);
    for _ in 0..n {
        let tag = r.u8();
        let t = match tag {
            0 => {
                let (sym, raw) = (Txt::new(r.str()), r.bool());
                let sp = r.u8();
                Tree::Token(Tok::Ident { sym, raw }, sp, get_sp(r))
            }
            1 => {
                let (name, raw) = (Txt::new(r.str()), r.bool());
                let sp = r.u8();
                Tree::Token(Tok::Lifetime { name, raw }, sp, get_sp(r))
            }
            2 => {
                let (kind, hashes, sym) = (r.u8(), r.u8(), Txt::new(r.str()));
                let suffix = r.opt_str().map(Txt::new);
                let sp = r.u8();
                Tree::Token(Tok::Lit { kind, hashes, sym, suffix }, sp, get_sp(r))
            }
            3 => {
                let op = Op::new(r.str().as_bytes());
                let sp = r.u8();
                Tree::Token(Tok::Op(op), sp, get_sp(r))
            }
            4 => {
                let (delim, sp) = (r.u8(), r.u8());
                stack.push((delim, sp, get_sp(r), std::mem::replace(&mut cur, alloc_ts(8))));
                continue;
            }
            5 => {
                let sp = r.u8();
                let close = get_sp(r);
                let (delim, open_spacing, open, outer) = stack.pop().expect("proc-macro host: unbalanced stream");
                let inner = std::mem::replace(&mut cur, outer);
                Tree::Group { delim, open, close, open_spacing, close_spacing: sp, stream: inner }
            }
            _ => {
                let (inner, block, text) = (r.bool(), r.bool(), Txt::new(r.str()));
                let sp = r.u8();
                Tree::Token(Tok::Doc { inner, block, text }, sp, get_sp(r))
            }
        };
        push_tree(Rc::get_mut(&mut cur).unwrap(), t);
    }
    cur
}

fn count(ts: &[Tree]) -> u32 {
    let mut n = 0;
    for t in ts {
        n += match t {
            Tree::Group { stream, .. } => 2 + count(stream),
            _ => 1,
        };
    }
    n
}

/// A stream to the compiler, in `get_stream`'s format.
pub fn put_stream(w: &mut W, ts: &[Tree]) {
    let n = count(ts);
    w.reserve(4 + (n as usize).saturating_mul(28));
    w.u32(n);
    put_trees(w, ts);
}

fn put_trees(w: &mut W, ts: &[Tree]) {
    for t in ts {
        match t {
            Tree::Token(tok, sp, s) => {
                match tok {
                    Tok::Ident { sym, raw } => {
                        w.u8(0);
                        w.str(sym);
                        w.bool(*raw);
                    }
                    Tok::Lifetime { name, raw } => {
                        w.u8(1);
                        w.str(name);
                        w.bool(*raw);
                    }
                    Tok::Lit { kind, hashes, sym, suffix } => {
                        w.u8(2);
                        w.u8(*kind);
                        w.u8(*hashes);
                        w.str(sym);
                        w.opt_str(suffix.as_deref());
                    }
                    Tok::Op(op) => {
                        w.u8(3);
                        w.str(op.as_str());
                    }
                    Tok::Doc { inner, block, text } => {
                        w.u8(6);
                        w.bool(*inner);
                        w.bool(*block);
                        w.str(text);
                    }
                }
                w.u8(*sp);
                put_sp(w, *s);
            }
            Tree::Group { delim, open, close, open_spacing, close_spacing, stream } => {
                w.u8(4);
                w.u8(*delim);
                w.u8(*open_spacing);
                put_sp(w, *open);
                put_trees(w, stream);
                w.u8(5);
                w.u8(*close_spacing);
                put_sp(w, *close);
            }
        }
    }
}

impl Server<'_> {
    /// A client tree from the bridge (a group's stream by its handle, which ends).
    pub fn get_tree(&mut self, r: &mut R) -> Result<Client, &'static str> {
        Ok(match r.u8() {
            0 => {
                let delim = r.u8();
                let stream = if r.u8() == 0 {
                    let h = r.u32();
                    Some(self.take(h)?)
                } else {
                    None
                };
                let (open, close, _entire) = (r.u32(), r.u32(), r.u32());
                Client::Group { delim, stream, open: self.sp(open)?, close: self.sp(close)? }
            }
            1 => {
                let (ch, joint, span) = (r.u8(), r.bool(), r.u32());
                Client::Punct { ch, joint, span: self.sp(span)? }
            }
            2 => {
                let (sym, raw, span) = (Txt::new(r.str()), r.bool(), r.u32());
                Client::Ident { sym, raw, span: self.sp(span)? }
            }
            _ => {
                let kind = r.u8();
                let hashes = if lit::is_raw(kind) { r.u8() } else { 0 };
                let sym = Txt::new(r.str());
                let suffix = r.opt_str().map(Txt::new);
                let span = r.u32();
                Client::Lit { kind, hashes, sym, suffix, span: self.sp(span)? }
            }
        })
    }

    pub fn put_lit(&mut self, w: &mut W, kind: u8, hashes: u8, sym: &str, suffix: Option<&str>, span: Sp) {
        w.u8(kind);
        if lit::is_raw(kind) {
            w.u8(hashes);
        }
        w.str(sym);
        w.opt_str(suffix);
        let h = self.span(span);
        w.u32(h);
    }

    /// A group as a client tree: its stream by a new handle.
    fn put_group(&mut self, w: &mut W, delim: u8, stream: Ts, open: Sp, close: Sp) {
        w.u8(0);
        w.u8(delim);
        w.u8(0);
        let h = self.ts(stream);
        w.u32(h);
        let (o, c, e) = (self.span(open), self.span(close), self.span(open.to(close)));
        w.u32(o);
        w.u32(c);
        w.u32(e);
    }

    fn put_punct(&mut self, w: &mut W, ch: u8, joint: bool, span: Sp) {
        w.u8(1);
        w.u8(ch);
        w.bool(joint);
        let h = self.span(span);
        w.u32(h);
    }

    fn put_ident(&mut self, w: &mut W, sym: &str, raw: bool, span: Sp) {
        w.u8(2);
        w.str(sym);
        w.bool(raw);
        let h = self.span(span);
        w.u32(h);
    }

    /// rustc's `FromInternal` for a stream, encoded as the client's trees as it goes (`client_count` of them).
    pub fn put_client_trees(&mut self, w: &mut W, ts: &[Tree]) {
        for t in ts {
            match t {
                Tree::Group { delim, open, close, stream, .. } => {
                    self.put_group(w, *delim, stream.clone(), *open, *close)
                }
                Tree::Token(tok, spacing, span) => {
                    let joint = *spacing == JOINT;
                    match tok {
                        Tok::Op(o) => {
                            let n = o.len();
                            if n == 1 {
                                self.put_punct(w, o.at(0), joint, *span);
                            } else {
                                // A span as long as the operator is split per character; another is kept whole.
                                let whole = span.hi >= span.lo && (span.hi - span.lo) as usize == n;
                                for i in 0..n {
                                    let sp = if whole {
                                        Sp { lo: span.lo + i as u32, hi: span.lo + i as u32 + 1, ..*span }
                                    } else {
                                        *span
                                    };
                                    self.put_punct(w, o.at(i), if i + 1 == n { joint } else { true }, sp);
                                }
                            }
                        }
                        Tok::Ident { sym, raw } => self.put_ident(w, sym, *raw, *span),
                        Tok::Lifetime { name, raw } => {
                            self.put_punct(w, b'\'', true, *span);
                            self.put_ident(w, name, *raw, *span);
                        }
                        Tok::Lit { kind, hashes, sym, suffix } => {
                            w.u8(3);
                            self.put_lit(w, *kind, *hashes, sym, suffix.as_deref(), *span);
                        }
                        Tok::Doc { inner, text, .. } => {
                            let mut escaped = String::new();
                            for ch in text.chars() {
                                escaped.extend(ch.escape_debug());
                            }
                            let sym = Txt::new(&escaped);
                            let mut stream = alloc_ts(3);
                            let sv = Rc::get_mut(&mut stream).unwrap();
                            sv.push(Tree::Token(Tok::Ident { sym: Txt::of("doc"), raw: false }, ALONE, *span));
                            sv.push(Tree::Token(Tok::Op(Op::ch(b'=')), ALONE, *span));
                            sv.push(Tree::Token(Tok::Lit { kind: lit::STR, hashes: 0, sym, suffix: None }, ALONE, *span));
                            self.put_punct(w, b'#', false, *span);
                            if *inner {
                                self.put_punct(w, b'!', false, *span);
                            }
                            self.put_group(w, BRACKET, stream, *span, *span);
                        }
                    }
                }
            }
        }
    }
}
