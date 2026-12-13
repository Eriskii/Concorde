//! The server's token streams, as rustc keeps them (`rustc_ast::tokenstream`): operators glued (`::`, `=>`, `..=`), a
//! spacing per token (`Alone`, `Joint`, `JointHidden`: the source had no space after it), doc comments as comments,
//! lifetimes as one token, groups with their delimiter spans. The proc-macro API splits and joins them as rustc's
//! `proc_macro_server` does (`into_trees`, `push_tree`).

use std::rc::Rc;

/// A span: byte range in the compiler's sources (global offsets), syntax context, file (`u32::MAX`: none).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Sp {
    pub lo: u32,
    pub hi: u32,
    pub ctx: u32,
    pub file: u32,
}

impl Sp {
    /// The span from `self`'s start to `b`'s end (rustc's `Span::to`, within one file).
    pub fn to(self, b: Sp) -> Sp {
        if self.file != b.file {
            return self;
        }
        Sp { lo: self.lo.min(b.lo), hi: self.hi.max(b.hi), ctx: self.ctx, file: self.file }
    }
}

pub const ALONE: u8 = 0;
pub const JOINT: u8 = 1;
pub const JOINT_HIDDEN: u8 = 2;

/// Delimiters as the bridge numbers them.
pub const PAREN: u8 = 0;
pub const BRACE: u8 = 1;
pub const BRACKET: u8 = 2;
pub const NO_DELIM: u8 = 3;

/// `bridge::LitKind` tags (the raw ones carry a hash count).
pub mod lit {
    pub const BYTE: u8 = 0;
    pub const CHAR: u8 = 1;
    pub const INTEGER: u8 = 2;
    pub const FLOAT: u8 = 3;
    pub const STR: u8 = 4;
    pub const STR_RAW: u8 = 5;
    pub const BYTE_STR: u8 = 6;
    pub const BYTE_STR_RAW: u8 = 7;
    pub const C_STR: u8 = 8;
    pub const C_STR_RAW: u8 = 9;
    pub const ERR: u8 = 10;

    pub fn is_raw(k: u8) -> bool {
        k == STR_RAW || k == BYTE_STR_RAW || k == C_STR_RAW
    }
}

#[derive(Clone, PartialEq, Debug)]
pub enum Tok {
    Ident {
        sym: String,
        raw: bool,
    },
    /// The name without its quote.
    Lifetime {
        name: String,
        raw: bool,
    },
    Lit {
        kind: u8,
        hashes: u8,
        sym: String,
        suffix: Option<String>,
    },
    /// Punctuation, glued as rustc's lexer glues it.
    Op(String),
    Doc {
        inner: bool,
        block: bool,
        text: String,
    },
}

impl Tok {
    pub fn is_op(&self) -> bool {
        matches!(self, Tok::Op(_))
    }
}

#[derive(Clone, Debug)]
pub enum Tree {
    Token(Tok, u8, Sp),
    Group { delim: u8, open: Sp, close: Sp, open_spacing: u8, close_spacing: u8, stream: Ts },
}

pub type Ts = Rc<Vec<Tree>>;

pub fn empty() -> Ts {
    Rc::new(Vec::new())
}

/// rustc's `Token::glue`: the token `a` followed jointly by `b` forms, if any.
pub fn glue(a: &Tok, b: &Tok) -> Option<Tok> {
    match (a, b) {
        (Tok::Op(x), Tok::Op(y)) => {
            let s = match (x.as_str(), y.as_str()) {
                ("=", "=") => "==",
                ("=", ">") => "=>",
                ("<", "=") => "<=",
                ("<", "<") => "<<",
                ("<", "<=") => "<<=",
                (">", "=") => ">=",
                (">", ">") => ">>",
                (">", ">=") => ">>=",
                ("!", "=") => "!=",
                ("+", "=") => "+=",
                ("-", "=") => "-=",
                ("-", ">") => "->",
                ("*", "=") => "*=",
                ("/", "=") => "/=",
                ("%", "=") => "%=",
                ("^", "=") => "^=",
                ("&", "=") => "&=",
                ("&", "&") => "&&",
                ("|", "=") => "|=",
                ("|", "|") => "||",
                ("<<", "=") => "<<=",
                (">>", "=") => ">>=",
                (".", ".") => "..",
                ("..", ".") => "...",
                ("..", "=") => "..=",
                (":", ":") => "::",
                _ => return None,
            };
            Some(Tok::Op(s.to_string()))
        }
        (Tok::Op(x), Tok::Ident { sym, raw }) if x == "'" => Some(Tok::Lifetime { name: sym.clone(), raw: *raw }),
        _ => None,
    }
}

/// `TokenStream::push_tree`: a token after a joint one is glued to it when the two form one.
pub fn push_tree(v: &mut Vec<Tree>, t: Tree) {
    let mut glued = None;
    if let Some(Tree::Token(last, sp, lspan)) = v.last() {
        if *sp == JOINT || *sp == JOINT_HIDDEN {
            if let Tree::Token(tok, spacing, span) = &t {
                if let Some(g) = glue(last, tok) {
                    glued = Some(Tree::Token(g, *spacing, lspan.to(*span)));
                }
            }
        }
    }
    match glued {
        Some(g) => {
            let n = v.len();
            v[n - 1] = g;
        }
        None => v.push(t),
    }
}

/// `TokenStream::push_stream`.
pub fn push_stream(v: &mut Vec<Tree>, s: &Ts) {
    let mut it = s.iter();
    if let Some(first) = it.next() {
        push_tree(v, first.clone());
    }
    v.extend(it.cloned());
}

/// A client tree, as decoded from the bridge (its stream already a server stream).
pub enum Client {
    Group { delim: u8, stream: Option<Ts>, open: Sp, close: Sp },
    Punct { ch: u8, joint: bool, span: Sp },
    Ident { sym: String, raw: bool, span: Sp },
    Lit { kind: u8, hashes: u8, sym: String, suffix: Option<String>, span: Sp },
}

/// rustc's `ToInternal` for a client tree: the internal trees it becomes (a negative number is `-` and the number).
pub fn to_internal(t: Client) -> Vec<Tree> {
    match t {
        Client::Punct { ch, joint, span } => {
            let s = (ch as char).to_string();
            vec![Tree::Token(Tok::Op(s), if joint { JOINT } else { ALONE }, span)]
        }
        Client::Group { delim, stream, open, close } => vec![Tree::Group {
            delim,
            open,
            close,
            open_spacing: ALONE,
            close_spacing: ALONE,
            stream: stream.unwrap_or_else(empty),
        }],
        Client::Ident { sym, raw, span } => vec![Tree::Token(Tok::Ident { sym, raw }, ALONE, span)],
        Client::Lit { kind, hashes, sym, suffix, span } => {
            if (kind == lit::INTEGER || kind == lit::FLOAT) && sym.starts_with('-') {
                let n = Tok::Lit { kind, hashes, sym: sym[1..].to_string(), suffix };
                return vec![Tree::Token(Tok::Op("-".into()), JOINT_HIDDEN, span), Tree::Token(n, ALONE, span)];
            }
            vec![Tree::Token(Tok::Lit { kind, hashes, sym, suffix }, ALONE, span)]
        }
    }
}

/// rustc's `FromInternal` for a stream: the client trees (operators split into one `Punct` per character, the last
/// joint as the operator was; a lifetime is `'` and its name; a doc comment the attribute `#[doc = ".."]`).
pub fn into_client(ts: &Ts, out: &mut Vec<Client>) {
    for t in ts.iter() {
        match t {
            Tree::Group { delim, open, close, stream, .. } => {
                out.push(Client::Group { delim: *delim, stream: Some(stream.clone()), open: *open, close: *close })
            }
            Tree::Token(tok, spacing, span) => {
                let joint = *spacing == JOINT;
                match tok {
                    Tok::Op(s) => {
                        let n = s.len();
                        for (i, ch) in s.bytes().enumerate() {
                            // A span as long as the operator is split per character; another is kept whole.
                            let sp = if (span.hi - span.lo) as usize == n && span.hi >= span.lo {
                                Sp { lo: span.lo + i as u32, hi: span.lo + i as u32 + 1, ..*span }
                            } else {
                                *span
                            };
                            out.push(Client::Punct { ch, joint: if i + 1 == n { joint } else { true }, span: sp });
                        }
                    }
                    Tok::Ident { sym, raw } => out.push(Client::Ident { sym: sym.clone(), raw: *raw, span: *span }),
                    Tok::Lifetime { name, raw } => {
                        out.push(Client::Punct { ch: b'\'', joint: true, span: *span });
                        out.push(Client::Ident { sym: name.clone(), raw: *raw, span: *span });
                    }
                    Tok::Lit { kind, hashes, sym, suffix } => out.push(Client::Lit {
                        kind: *kind,
                        hashes: *hashes,
                        sym: sym.clone(),
                        suffix: suffix.clone(),
                        span: *span,
                    }),
                    Tok::Doc { inner, text, .. } => {
                        let mut escaped = String::new();
                        for ch in text.chars() {
                            escaped.extend(ch.escape_debug());
                        }
                        let stream = vec![
                            Tree::Token(Tok::Ident { sym: "doc".into(), raw: false }, ALONE, *span),
                            Tree::Token(Tok::Op("=".into()), ALONE, *span),
                            Tree::Token(
                                Tok::Lit { kind: lit::STR, hashes: 0, sym: escaped, suffix: None },
                                ALONE,
                                *span,
                            ),
                        ];
                        out.push(Client::Punct { ch: b'#', joint: false, span: *span });
                        if *inner {
                            out.push(Client::Punct { ch: b'!', joint: false, span: *span });
                        }
                        out.push(Client::Group {
                            delim: BRACKET,
                            stream: Some(Rc::new(stream)),
                            open: *span,
                            close: *span,
                        });
                    }
                }
            }
        }
    }
}
