//! The body level of the token-soup generator: statements, expressions and patterns shaped like the grammar (so the
//! interpreter gets deep into it) and mostly valid; damage (see `soup_items.rs`) breaks them.
#![allow(dead_code)]

use super::soup::Gen;
use concorde_lex::{TokenKind as K, sym};

const BIN_OPS: [&str; 20] =
    ["+", "-", "*", "/", "%", "^", "&", "|", "<<", ">>", "==", "!=", "<", "<=", ">", ">=", "&&", "||", "+=", ">>="];

impl Gen {
    pub fn block(&mut self, d: usize) {
        self.group(K::OpenBrace, K::CloseBrace, |g| g.stmts(d));
    }

    /// A statement list, sometimes long enough for the machine to cut it into chunks, ending in a tail expression
    /// now and then.
    pub fn stmts(&mut self, d: usize) {
        if self.rng.chance(15) {
            self.punct("#");
            self.punct("!");
            self.group(K::OpenBracket, K::CloseBracket, |g| g.ident());
        }
        let n = if self.rng.chance(8) { 30 + self.rng.below(60) } else { self.rng.below(5) };
        for _ in 0..n {
            self.stmt(d);
        }
        if self.rng.chance(40) {
            self.expr(d);
        }
    }

    pub fn stmt(&mut self, d: usize) {
        let kind = self.rng.below(if d == 0 { 4 } else { 12 });
        if matches!(kind, 0..=2) && self.rng.chance(15) {
            self.attrs();
        }
        match kind {
            0 | 1 => {
                self.expr(d);
                self.punct(";");
            }
            2 => {
                self.kw(sym::KW_LET);
                self.pat(d.min(2));
                if self.rng.chance(40) {
                    self.punct(":");
                    self.ty(2);
                }
                if self.rng.chance(85) {
                    self.punct("=");
                    self.expr(d);
                    if self.rng.chance(10) {
                        self.kw(sym::KW_ELSE);
                        self.block(d.saturating_sub(1));
                    }
                }
                self.punct(";");
            }
            3 => self.punct(";"),
            4 => {
                self.epath(1);
                self.punct("!");
                let semi = self.rng.chance(60);
                self.group(K::OpenBrace, K::CloseBrace, |g| g.list(3, |g| g.lit()));
                if semi {
                    self.punct(";");
                }
            }
            5 => {
                self.kw(sym::KW_FN);
                self.ident();
                self.group(K::OpenParen, K::CloseParen, |g| {
                    g.list(2, |g| {
                        g.pat(0);
                        g.punct(":");
                        g.ty(1)
                    })
                });
                self.block(d - 1);
            }
            6 => self.item(d - 1),
            7..=9 => {
                // Block-like expression statements, with and without a following `;`.
                self.expr_stmt_block(d);
                if self.rng.chance(30) {
                    self.punct(";");
                }
            }
            _ => {
                self.expr(d);
                self.punct(";");
            }
        }
    }

    fn expr_stmt_block(&mut self, d: usize) {
        match self.rng.below(6) {
            0 => self.if_expr(d - 1),
            1 => self.match_expr(d - 1),
            2 => self.block(d - 1),
            3 => {
                self.loop_expr(d - 1);
            }
            4 => {
                self.kw(sym::KW_UNSAFE);
                self.block(d - 1);
            }
            _ => {
                self.epath(0);
                self.punct("!");
                self.group(K::OpenBrace, K::CloseBrace, |g| g.list(2, |g| g.lit()));
            }
        }
    }

    pub fn expr(&mut self, d: usize) {
        self.expr_in(d, false);
    }

    /// A path in expression or pattern position: generic arguments only after `::` (turbofish).
    pub fn epath(&mut self, d: usize) {
        if self.rng.chance(8) {
            self.punct("::");
        }
        for i in 0..1 + self.rng.below(3) {
            if i > 0 {
                self.punct("::");
            }
            self.ident();
            if d > 0 && self.rng.chance(12) {
                self.punct("::");
                self.punct("<");
                self.list_min(1, 2, |g| g.ty(d - 1));
                self.punct(">");
            }
        }
    }

    /// An expression; `ns`: struct literals are not allowed (heads of `if`, `while`, `match`, `for`).
    pub fn expr_in(&mut self, d: usize, ns: bool) {
        if d > 0 && self.rng.chance(4) {
            // A range without a start.
            let op = if self.rng.chance(50) { ".." } else { "..=" };
            self.punct(op);
            if self.rng.chance(70) {
                self.unary(d - 1, ns);
            }
            return;
        }
        self.unary(d, ns);
        // A chain of binary operators, casts and ranges.
        while d > 0 && self.rng.chance(22) {
            match self.rng.below(10) {
                0 => {
                    self.kw(sym::KW_AS);
                    self.ty(1);
                }
                1 => {
                    let op = if self.rng.chance(50) { ".." } else { "..=" };
                    self.punct(op);
                    if self.rng.chance(70) {
                        self.unary(d - 1, ns);
                    }
                    return;
                }
                2 => {
                    self.punct("=");
                    self.expr_in(d - 1, ns);
                    return;
                }
                _ => {
                    let op = BIN_OPS[self.rng.below(BIN_OPS.len())];
                    self.punct(op);
                    self.unary(d - 1, ns);
                }
            }
        }
    }

    fn unary(&mut self, d: usize, ns: bool) {
        if d > 0 && self.rng.chance(15) {
            match self.rng.below(5) {
                0 => self.punct("-"),
                1 => self.punct("!"),
                2 => self.punct("*"),
                3 => {
                    self.punct("&");
                    if self.rng.chance(30) {
                        self.kw(sym::KW_MUT);
                    }
                }
                _ => {
                    self.punct("&&");
                }
            }
        }
        self.postfix(d, ns);
    }

    fn postfix(&mut self, d: usize, ns: bool) {
        let more = self.atom(d, ns);
        while more && d > 0 && self.rng.chance(35) {
            match self.rng.below(7) {
                0 | 1 => {
                    self.punct(".");
                    self.ident();
                    if self.rng.chance(20) {
                        self.punct("::");
                        self.punct("<");
                        self.list_min(1, 2, |g| g.ty(1));
                        self.punct(">");
                    }
                    self.group(K::OpenParen, K::CloseParen, |g| g.list(3, |g| g.expr(d - 1)));
                }
                2 => {
                    self.punct(".");
                    if self.rng.chance(50) {
                        self.ident();
                    } else {
                        self.toks.push((K::LitInt as u8, 0, u32::MAX));
                    }
                }
                3 => self.group(K::OpenBracket, K::CloseBracket, |g| g.expr(d - 1)),
                4 => self.group(K::OpenParen, K::CloseParen, |g| g.list(3, |g| g.expr(d - 1))),
                5 => self.punct("?"),
                _ => {
                    self.punct(".");
                    self.kw(sym::KW_AWAIT);
                }
            }
        }
    }

    /// An operand; false for those that no `?`, `.x` or call can follow (`break`, `continue`, `return`, `..`).
    fn atom(&mut self, d: usize, ns: bool) -> bool {
        match self.rng.below(if d == 0 { 3 } else { 22 }) {
            0 => self.lit(),
            1 | 2 => self.epath(d.min(1)),
            3 => {
                let t = if self.rng.chance(50) { sym::KW_TRUE } else { sym::KW_FALSE };
                self.kw(t);
            }
            4 => self.group(K::OpenParen, K::CloseParen, |g| g.list(3, |g| g.expr(d - 1))),
            5 => self.group(K::OpenBracket, K::CloseBracket, |g| {
                g.expr(d - 1);
                if g.rng.chance(40) {
                    g.punct(";");
                    g.expr(d - 1);
                } else {
                    for _ in 0..g.rng.below(12) {
                        g.punct(",");
                        g.expr(d - 1);
                    }
                }
            }),
            6 if !ns => {
                self.epath(1);
                self.group(K::OpenBrace, K::CloseBrace, |g| {
                    g.list(4, |g| {
                        g.ident();
                        if g.rng.chance(70) {
                            g.punct(":");
                            g.expr(d - 1);
                        }
                    });
                    if g.rng.chance(20) {
                        g.punct("..");
                        if g.rng.chance(60) {
                            g.expr(d - 1);
                        }
                    }
                });
            }
            7 => self.if_expr(d - 1),
            8 => self.match_expr(d - 1),
            9 => self.loop_expr(d - 1),
            10 => self.block(d - 1),
            11 => {
                if self.rng.chance(30) {
                    self.kw(sym::KW_MOVE);
                }
                if self.rng.chance(20) {
                    self.punct("||");
                } else {
                    self.punct("|");
                    self.list(3, |g| {
                        g.pat(0);
                        if g.rng.chance(30) {
                            g.punct(":");
                            g.ty(1);
                        }
                    });
                    self.punct("|");
                }
                if self.rng.chance(15) {
                    self.punct("->");
                    self.ty(1);
                    self.block(d - 1);
                } else {
                    self.expr_in(d - 1, ns);
                }
            }
            12 => {
                self.kw(sym::KW_RETURN);
                if self.rng.chance(60) {
                    self.expr_in(d - 1, ns);
                }
                return false;
            }
            13 => {
                self.kw(sym::KW_BREAK);
                if self.rng.chance(30) {
                    self.toks.push((K::Lifetime as u8, 0, 70));
                }
                if self.rng.chance(40) {
                    self.expr_in(d - 1, ns);
                }
                return false;
            }
            14 => {
                self.kw(sym::KW_CONTINUE);
                return false;
            }
            15 => {
                self.epath(1);
                self.punct("!");
                let (o, c) = [(K::OpenParen, K::CloseParen), (K::OpenBracket, K::CloseBracket)][self.rng.below(2)];
                self.group(o, c, |g| g.list(3, |g| g.lit()));
            }
            16 => {
                self.kw(sym::KW_UNSAFE);
                self.block(d - 1);
            }
            17 => {
                self.kw(sym::KW_ASYNC);
                if self.rng.chance(40) {
                    self.kw(sym::KW_MOVE);
                }
                self.block(d - 1);
            }
            18 => {
                self.punct("<");
                self.ty(1);
                self.kw(sym::KW_AS);
                self.epath(1);
                self.punct(">");
                self.punct("::");
                self.ident();
            }
            20 => self.kw(sym::UNDERSCORE),
            _ => self.lit(),
        }
        true
    }
}
