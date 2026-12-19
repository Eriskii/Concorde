//! Random token streams for the differential fuzz test: grammar-shaped item soup (so the interpreter gets deep into
//! the grammar) plus damage (deleted, duplicated and retyped tokens, so every error path runs).
#![allow(dead_code)]

use concorde_lex::{TokenFlags, TokenKind as K, sym};

pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() >> 11) as usize % n.max(1)
    }

    pub fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }
}

pub(super) type Tok = (u8, u8, u32);

pub struct Gen {
    pub rng: Rng,
    pub toks: Vec<Tok>,
}

pub(super) const KEYWORDS: [u32; 24] = [
    sym::KW_FN, sym::KW_STRUCT, sym::KW_ENUM, sym::KW_IMPL, sym::KW_TRAIT, sym::KW_MOD, sym::KW_USE, sym::KW_PUB,
    sym::KW_CONST, sym::KW_STATIC, sym::KW_TYPE, sym::KW_WHERE, sym::KW_FOR, sym::KW_DYN, sym::KW_UNSAFE,
    sym::KW_EXTERN, sym::KW_SELF_LOWER, sym::KW_CRATE, sym::KW_SUPER, sym::KW_MUT, sym::KW_AS, sym::KW_ASYNC,
    sym::UNDERSCORE, sym::UNION,
];

/// Words that are keywords for the lexer but valid names for the grammar.
pub(super) const WEAK: [u32; 2] = [sym::RAW, sym::BUILTIN];

impl Gen {
    pub fn new(seed: u64) -> Gen {
        Gen { rng: Rng(seed | 1), toks: Vec::new() }
    }

    pub(super) fn kw(&mut self, s: u32) {
        self.toks.push((K::Ident as u8, 0, s));
    }

    pub(super) fn either_kw(&mut self, a: u32, b: u32) {
        let s = if self.rng.chance(50) { a } else { b };
        self.kw(s);
    }

    pub(super) fn ident(&mut self) {
        let s = if self.rng.chance(6) { WEAK[self.rng.below(WEAK.len())] } else { 60 + self.rng.below(40) as u32 };
        self.kw(s);
    }

    /// Punctuation characters; all but the last are joint (as the lexer marks `::`, `->`, `..=`).
    pub(super) fn punct(&mut self, chars: &str) {
        let n = chars.len();
        for (i, ch) in chars.bytes().enumerate() {
            let joint = if i + 1 < n { TokenFlags::JOINT } else { 0 };
            self.toks.push((K::Punct as u8, joint, ch as u32));
        }
    }

    pub(super) fn lit(&mut self) {
        let k = [K::LitInt, K::LitStr, K::LitChar, K::LitFloat, K::LitByteStr][self.rng.below(5)];
        self.toks.push((k as u8, 0, u32::MAX));
    }

    pub(super) fn group(&mut self, open: K, close: K, f: impl FnOnce(&mut Gen)) {
        self.toks.push((open as u8, 0, b'(' as u32));
        f(self);
        self.toks.push((close as u8, 0, b')' as u32));
    }

    pub(super) fn parens(&mut self, f: impl FnOnce(&mut Gen)) {
        self.group(K::OpenParen, K::CloseParen, f);
    }

    pub(super) fn brackets(&mut self, f: impl FnOnce(&mut Gen)) {
        self.group(K::OpenBracket, K::CloseBracket, f);
    }

    pub(super) fn braces(&mut self, f: impl FnOnce(&mut Gen)) {
        self.group(K::OpenBrace, K::CloseBrace, f);
    }

    pub(super) fn angles(&mut self, f: impl FnOnce(&mut Gen)) {
        self.punct("<");
        f(self);
        self.punct(">");
    }

    pub(super) fn lifetime(&mut self) {
        self.toks.push((K::Lifetime as u8, 0, 70));
    }

    pub(super) fn qpath(&mut self, ty_d: usize, path: impl FnOnce(&mut Gen)) {
        self.angles(|g| {
            g.ty(ty_d);
            g.kw(sym::KW_AS);
            path(g);
        });
        self.punct("::");
        self.ident();
    }

    pub(super) fn list(&mut self, max: usize, f: impl FnMut(&mut Gen)) {
        self.list_min(0, max, f)
    }

    /// Comma-separated items, at least `min` of them (`<>` and `[()]`-like empties are not what we want to test).
    pub(super) fn list_min(&mut self, min: usize, max: usize, mut f: impl FnMut(&mut Gen)) {
        let n = min + self.rng.below(max + 1 - min);
        for i in 0..n {
            if i > 0 {
                self.punct(",");
            }
            f(self);
        }
        if n > 0 && self.rng.chance(20) {
            self.punct(",");
        }
    }

    pub(super) fn path(&mut self, d: usize) {
        if self.rng.chance(10) {
            self.punct("::");
        }
        for i in 0..1 + self.rng.below(3) {
            if i > 0 {
                self.punct("::");
            }
            self.ident();
            if d > 0 && self.rng.chance(25) {
                self.angles(|g| g.list_min(1, 3, |g| g.ty(d - 1)));
            }
        }
    }

    pub(super) fn ty(&mut self, d: usize) {
        match self.rng.below(if d == 0 { 2 } else { 11 }) {
            0 | 1 => self.path(d),
            2 => {
                self.punct("&");
                if self.rng.chance(30) {
                    self.lifetime();
                }
                if self.rng.chance(30) {
                    self.kw(sym::KW_MUT);
                }
                self.ty(d - 1)
            }
            3 => self.parens(|g| g.list(3, |g| g.ty(d - 1))),
            4 => self.brackets(|g| {
                g.ty(d - 1);
                if g.rng.chance(50) {
                    g.punct(";");
                    if g.rng.chance(60) { g.lit(); } else { g.expr(1); }
                }
            }),
            5 => {
                self.punct("*");
                self.either_kw(sym::KW_CONST, sym::KW_MUT);
                self.ty(d - 1)
            }
            6 => {
                self.kw(sym::KW_FN);
                self.parens(|g| g.list(3, |g| g.ty(d - 1)));
                if self.rng.chance(50) {
                    self.punct("->");
                    self.ty(d - 1)
                }
            }
            7 => {
                self.either_kw(sym::KW_DYN, sym::KW_IMPL);
                self.path(d - 1);
                if self.rng.chance(30) {
                    self.punct("+");
                    self.path(d - 1)
                }
            }
            8 => self.punct("!"),
            9 => self.qpath(d - 1, |g| g.path(d - 1)),
            _ => self.kw(sym::UNDERSCORE),
        }
    }

    pub(super) fn generics(&mut self) {
        if self.rng.chance(30) {
            self.angles(|g| {
                g.list_min(1, 3, |g| {
                    if g.rng.chance(20) {
                        g.lifetime();
                    } else {
                        g.ident();
                        if g.rng.chance(40) {
                            g.punct(":");
                            g.path(1);
                        }
                        if g.rng.chance(15) {
                            g.punct("=");
                            g.ty(1);
                        }
                    }
                });
            });
        }
    }

    pub(super) fn attrs(&mut self) {
        while self.rng.chance(25) {
            self.punct("#");
            self.brackets(|g| {
                g.ident();
                if g.rng.chance(50) {
                    g.parens(|g| g.list_min(1, 3, |g| g.ident()));
                }
            });
        }
    }
}
