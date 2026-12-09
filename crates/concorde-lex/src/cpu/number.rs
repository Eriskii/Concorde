//! Numeric literals: a port of `lex_number` and its helpers from `shaders/lex_token.metal`.

use super::cls::{Src, is_digit};
use super::token::{LIT_FLOAT, LIT_INT, T, mk, mk_err};
use crate::token::{NO_SYM, error_code as ec};

const fn ch(c: u8) -> u32 {
    c as u32
}

impl Src<'_> {
    fn eat_dec(&self, i: &mut usize) -> bool {
        let mut any = false;
        loop {
            let c = self.rd(*i);
            if c == ch(b'_') {
                *i += 1;
            } else if is_digit(c) {
                any = true;
                *i += 1;
            } else {
                return any;
            }
        }
    }

    fn eat_hex(&self, i: &mut usize) -> bool {
        let mut any = false;
        loop {
            let c = self.rd(*i);
            if c == ch(b'_') {
                *i += 1;
            } else if is_digit(c) || (c | 32).wrapping_sub(97) < 6 {
                any = true;
                *i += 1;
            } else {
                return any;
            }
        }
    }

    fn eat_exponent(&self, i: &mut usize) -> bool {
        let c = self.rd(*i);
        if c == ch(b'-') || c == ch(b'+') {
            *i += 1;
        }
        self.eat_dec(i)
    }

    pub fn lex_number(&self, p: usize) -> T {
        let mut i = p + 1;
        let mut base = 10u32;
        let (mut fin, mut is_float, mut empty_int, mut empty_exp) = (false, false, false, false);
        if self.at(p) == b'0' {
            let c = self.rd(i);
            if c == ch(b'b') || c == ch(b'o') {
                base = if c == ch(b'b') { 2 } else { 8 };
                i += 1;
                if !self.eat_dec(&mut i) {
                    empty_int = true;
                    fin = true;
                }
            } else if c == ch(b'x') {
                base = 16;
                i += 1;
                if !self.eat_hex(&mut i) {
                    empty_int = true;
                    fin = true;
                }
            } else if is_digit(c) || c == ch(b'_') {
                self.eat_dec(&mut i);
            } else if c != ch(b'.') && c != ch(b'e') && c != ch(b'E') {
                fin = true;
            }
        } else {
            self.eat_dec(&mut i);
        }
        if !fin {
            let c = self.rd(i);
            if c == ch(b'.') && self.rd(i + 1) != ch(b'.') && !self.id_start_at(i + 1) {
                i += 1;
                is_float = true;
                if is_digit(self.rd(i)) {
                    self.eat_dec(&mut i);
                    let e = self.rd(i);
                    if e == ch(b'e') || e == ch(b'E') {
                        i += 1;
                        empty_exp = !self.eat_exponent(&mut i);
                    }
                }
            } else if c == ch(b'e') || c == ch(b'E') {
                i += 1;
                is_float = true;
                empty_exp = !self.eat_exponent(&mut i);
            }
        }
        let sstart = i;
        let se = self.eat_identifier(i);
        let mut code = 0;
        if is_float {
            if empty_exp {
                code = ec::EMPTY_EXPONENT;
            } else if base != 10 {
                code = ec::NONDECIMAL_FLOAT;
            }
        } else if empty_int {
            code = ec::EMPTY_INT;
        } else if base == 2 || base == 8 {
            for k in p + 2..sstart {
                let c = self.at(k) as u32;
                if c != ch(b'_') && c.wrapping_sub(48) >= base {
                    code = ec::BAD_DIGIT;
                }
            }
        }
        if code != 0 {
            return mk_err(code, se);
        }
        mk(if is_float { LIT_FLOAT } else { LIT_INT }, se, 0, if se > sstart { sstart as u32 } else { NO_SYM })
    }
}
