//! Control flow and patterns of the token-soup generator: `if`, `match`, loops and patterns (see `soup_expr.rs`).
#![allow(dead_code)]

use super::soup::Gen;
use concorde_lex::{TokenKind as K, sym};

impl Gen {
    pub fn if_expr(&mut self, d: usize) {
        self.kw(sym::KW_IF);
        self.cond(d);
        self.block(d);
        let chain = if self.rng.chance(10) { 3 + self.rng.below(40) } else { self.rng.below(3) };
        for _ in 0..chain {
            self.kw(sym::KW_ELSE);
            if self.rng.chance(80) {
                self.kw(sym::KW_IF);
                self.cond(d);
            }
            self.block(d);
        }
    }

    pub(super) fn cond(&mut self, d: usize) {
        if self.rng.chance(25) {
            self.kw(sym::KW_LET);
            self.pat(1);
            self.punct("=");
            self.expr_in(d, true);
            if self.rng.chance(30) {
                self.punct("&&");
                self.expr_in(d, true);
            }
        } else {
            self.expr_in(d, true);
        }
    }

    pub fn match_expr(&mut self, d: usize) {
        self.kw(sym::KW_MATCH);
        self.expr_in(d, true);
        let arms = if self.rng.chance(10) { 20 + self.rng.below(50) } else { self.rng.below(5) };
        self.group(K::OpenBrace, K::CloseBrace, |g| {
            for _ in 0..arms {
                g.pat(1);
                if g.rng.chance(20) {
                    g.kw(sym::KW_IF);
                    g.expr(d.min(1));
                }
                g.punct("=>");
                if g.rng.chance(40) {
                    g.block(d);
                    if g.rng.chance(30) {
                        g.punct(",");
                    }
                } else {
                    g.expr(d.min(2));
                    g.punct(",");
                }
            }
        });
    }

    pub fn loop_expr(&mut self, d: usize) {
        if self.rng.chance(20) {
            self.toks.push((K::Lifetime as u8, 0, 70));
            self.punct(":");
        }
        match self.rng.below(3) {
            0 => self.kw(sym::KW_LOOP),
            1 => {
                self.kw(sym::KW_WHILE);
                self.cond(d);
            }
            _ => {
                self.kw(sym::KW_FOR);
                self.pat(1);
                self.kw(sym::KW_IN);
                self.expr_in(d, true);
            }
        }
        self.block(d);
    }

    pub fn pat(&mut self, d: usize) {
        match self.rng.below(if d == 0 { 4 } else { 11 }) {
            0 => self.kw(sym::UNDERSCORE),
            1 | 2 => {
                if self.rng.chance(20) {
                    self.kw(sym::KW_REF);
                }
                if self.rng.chance(20) {
                    self.kw(sym::KW_MUT);
                }
                self.ident();
            }
            3 => self.lit(),
            4 => self.group(K::OpenParen, K::CloseParen, |g| g.list(3, |g| g.pat(d - 1))),
            5 => {
                self.epath(1);
                self.group(K::OpenParen, K::CloseParen, |g| g.list(3, |g| g.pat(d - 1)));
            }
            6 => {
                self.epath(1);
                self.group(K::OpenBrace, K::CloseBrace, |g| {
                    g.list(3, |g| {
                        g.ident();
                        if g.rng.chance(50) {
                            g.punct(":");
                            g.pat(d - 1);
                        }
                    });
                    if g.rng.chance(30) {
                        g.punct("..");
                    }
                });
            }
            7 => self.group(K::OpenBracket, K::CloseBracket, |g| g.list(3, |g| g.pat(d - 1))),
            8 => {
                self.pat(d - 1);
                self.punct("|");
                self.pat(d - 1);
            }
            9 => {
                self.punct("&");
                self.pat(d - 1);
            }
            _ => {
                self.lit();
                self.punct("..=");
                self.lit();
            }
        }
    }
}
