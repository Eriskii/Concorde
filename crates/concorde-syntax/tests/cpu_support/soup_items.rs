//! The item level of the token-soup generator: items, damage and whole corpora (see `soup.rs`).
#![allow(dead_code)]

use super::Host;
use super::soup::{Gen, Rng};
use concorde_lex::{TokenFlags, TokenKind as K, sym};

impl Gen {
    pub fn item(&mut self, d: usize) {
        self.attrs();
        if self.rng.chance(40) {
            self.kw(sym::KW_PUB);
            if self.rng.chance(15) {
                self.group(K::OpenParen, K::CloseParen, |g| g.kw(sym::KW_CRATE));
            }
        }
        match self.rng.below(if d == 0 { 7 } else { 10 }) {
            0 => {
                self.kw(sym::KW_FN);
                self.ident();
                self.generics();
                self.group(K::OpenParen, K::CloseParen, |g| {
                    g.list(3, |g| {
                        g.ident();
                        g.punct(":");
                        g.ty(2)
                    })
                });
                if self.rng.chance(50) {
                    self.punct("->");
                    self.ty(2)
                }
                match self.rng.below(100) {
                    0..=59 => self.block(d),
                    // Not statements at all: the body parser's error paths.
                    60 => self.group(K::OpenBrace, K::CloseBrace, |g| g.list(8, |g| g.lit())),
                    _ => self.punct(";"),
                }
            }
            1 => {
                self.kw(sym::KW_STRUCT);
                self.ident();
                self.generics();
                match self.rng.below(3) {
                    0 => self.punct(";"),
                    1 => self.group(K::OpenBrace, K::CloseBrace, |g| {
                        g.list(4, |g| {
                            g.ident();
                            g.punct(":");
                            g.ty(2)
                        })
                    }),
                    _ => {
                        self.group(K::OpenParen, K::CloseParen, |g| g.list(3, |g| g.ty(2)));
                        self.punct(";")
                    }
                }
            }
            2 => {
                self.kw(sym::KW_ENUM);
                self.ident();
                self.generics();
                self.group(K::OpenBrace, K::CloseBrace, |g| {
                    g.list(4, |g| {
                        g.ident();
                        if g.rng.chance(30) {
                            g.group(K::OpenParen, K::CloseParen, |g| g.list(2, |g| g.ty(1)));
                        }
                        if g.rng.chance(20) {
                            g.punct("=");
                            g.expr(1);
                        }
                    })
                });
            }
            3 => {
                self.kw(sym::KW_USE);
                self.path(0);
                if self.rng.chance(40) {
                    self.punct("::");
                    self.group(K::OpenBrace, K::CloseBrace, |g| g.list(3, |g| g.ident()));
                }
                self.punct(";");
            }
            4 => {
                self.kw(sym::KW_CONST);
                self.ident();
                self.punct(":");
                self.ty(2);
                self.punct("=");
                self.expr(2);
                self.punct(";");
            }
            5 => {
                self.kw(sym::KW_TYPE);
                self.ident();
                self.generics();
                self.punct("=");
                self.ty(2);
                self.punct(";");
            }
            6 => {
                self.path(0);
                self.punct("!");
                self.group(K::OpenParen, K::CloseParen, |g| g.list(3, |g| g.lit()));
                self.punct(";");
            }
            7 => {
                let is_impl = self.rng.chance(50);
                self.kw(if is_impl { sym::KW_IMPL } else { sym::KW_TRAIT });
                if is_impl {
                    self.generics();
                    self.path(1);
                    if self.rng.chance(40) {
                        self.kw(sym::KW_FOR);
                        self.ty(1);
                    }
                } else {
                    self.ident();
                    self.generics();
                }
                if self.rng.chance(20) {
                    self.kw(sym::KW_WHERE);
                    self.ident();
                    self.punct(":");
                    self.path(1);
                }
                let n = if self.rng.chance(30) { 60 } else { 4 };
                self.group(K::OpenBrace, K::CloseBrace, |g| {
                    for _ in 0..g.rng.below(n) {
                        g.item(d - 1);
                    }
                });
            }
            8 => {
                self.kw(sym::KW_MOD);
                self.ident();
                let n = if self.rng.chance(30) { 80 } else { 3 };
                self.group(K::OpenBrace, K::CloseBrace, |g| {
                    for _ in 0..g.rng.below(n) {
                        g.item(d - 1);
                    }
                });
            }
            _ => {
                self.kw(sym::KW_EXTERN);
                self.toks.push((K::LitStr as u8, 0, u32::MAX));
                self.group(K::OpenBrace, K::CloseBrace, |g| {
                    for _ in 0..g.rng.below(3) {
                        g.item(0);
                    }
                });
            }
        }
    }

    /// Applies `n` random edits: delete, duplicate, retype to a delimiter, or toggle a joint flag.
    pub fn damage(&mut self, n: usize) {
        for _ in 0..n {
            if self.toks.is_empty() {
                return;
            }
            let i = self.rng.below(self.toks.len());
            match self.rng.below(5) {
                0 => {
                    self.toks.remove(i);
                }
                1 => self.toks.insert(i, self.toks[i]),
                2 => {
                    let k = [K::OpenParen, K::CloseParen, K::OpenBracket, K::CloseBracket, K::OpenBrace, K::CloseBrace]
                        [self.rng.below(6)];
                    self.toks[i].0 = k as u8;
                }
                3 => self.toks[i].1 ^= TokenFlags::JOINT,
                _ => self.toks[i].2 = self.rng.below(120) as u32,
            }
        }
    }
}

/// A multi-file corpus: `files` random item lists, damaged with `damage` edits per file with probability
/// `damage_percent`. Token `lo` values grow by 4 and each file starts exactly at its first token.
pub fn corpus(seed: u64, files: usize, damage_percent: usize) -> Host {
    let mut h = Host::default();
    let mut lo = 0u32;
    let mut rng = Rng(seed ^ 0x9E37_79B9_7F4A_7C15);
    for _ in 0..files {
        let mut g = Gen::new(rng.next());
        for _ in 0..rng.below(14) {
            g.item(3);
        }
        if rng.chance(damage_percent) {
            g.damage(1 + rng.below(4));
        }
        h.file_start.push(lo);
        for (k, f, a) in g.toks {
            h.kind.push(k);
            h.flags.push(f);
            h.lo.push(lo);
            h.aux.push(a);
            lo += 4;
        }
        lo += 4 * rng.below(2) as u32;
    }
    h.file_start.push(lo);
    h
}
