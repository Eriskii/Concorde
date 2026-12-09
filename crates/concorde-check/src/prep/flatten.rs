//! The expander's body arena (macro expansions hang off their invocation nodes) to a flat `Body`.

use crate::ast::{Body, NONE, k, lit};
use concorde_expand::arena::k as xk;
use concorde_expand::driver::Expander;

pub struct Flattener<'a> {
    pub ex: &'a Expander,
    pub b: Body,
}

fn is_stmt(kind: u16) -> bool {
    matches!(kind, k::STMT_LET | k::STMT_EXPR | k::STMT_SEMI | k::STMT_MACRO)
}

impl<'a> Flattener<'a> {
    fn span(&self, i: usize) -> [u32; 2] {
        let a = &self.ex.arena;
        let (lo, hi) = (a.tok_lo[i] as usize, a.tok_hi[i] as usize);
        match (self.ex.toks.lo.get(lo), hi.checked_sub(1).and_then(|h| self.ex.toks.hi.get(h))) {
            (Some(&l), Some(&h)) => [l, h],
            _ => [NONE, NONE],
        }
    }

    fn lit_class(&self, tok: u32) -> (u8, u32) {
        let t = &self.ex.toks;
        let (kd, aux) = (t.kind[tok as usize], t.aux[tok as usize]);
        let c = match kd {
            0 => lit::BOOL,
            2 => lit::INT,
            3 => lit::FLOAT,
            4 => lit::CHAR,
            5 => lit::BYTE,
            6 | 9 => lit::STR,
            7 | 10 => lit::BYTESTR,
            8 | 11 => lit::CSTR,
            _ => 0,
        };
        let suffix = if matches!(kd, 2 | 3 | 4 | 5 | 6 | 7) && aux != NONE { aux } else { NONE };
        (c, suffix)
    }

    fn int_value(&self, tok: u32) -> u64 {
        let t = &self.ex.toks;
        let (lo, hi) = (t.lo[tok as usize] as usize, t.hi[tok as usize] as usize);
        let bytes = self.ex.src.text(lo as u32, hi as u32);
        let s: String = String::from_utf8_lossy(bytes).replace('_', "");
        let (digits, radix) = if let Some(r) = s.strip_prefix("0x") {
            (r, 16)
        } else if let Some(r) = s.strip_prefix("0b") {
            (r, 2)
        } else if let Some(r) = s.strip_prefix("0o") {
            (r, 8)
        } else {
            (&s[..], 10)
        };
        let end = digits.find(|c: char| !c.is_digit(radix)).unwrap_or(digits.len());
        u64::from_str_radix(&digits[..end], radix).unwrap_or(u64::MAX)
    }

    fn exp_roots(&self, i: usize) -> Option<Vec<usize>> {
        let e = *self.ex.exp_of.get(&(i as u32))?;
        let mut r = self.ex.expansions[e as usize].root;
        let mut out = vec![];
        let a = &self.ex.arena;
        while r != NONE && (r as usize) < a.len() && a.parent[r as usize] == i as u32 {
            out.push(r as usize);
            r += a.size[r as usize];
        }
        Some(out)
    }

    /// Emits the arena node `i` under `parent`; returns whether something was emitted.
    pub fn emit(&mut self, i: usize, parent: u32) {
        let ex = self.ex;
        let a = &ex.arena;
        let kd = a.kind(i);
        if matches!(kd, xk::E_MACRO | xk::STMT_MACRO | xk::PAT_MACRO | xk::TY_MACRO) {
            match self.exp_roots(i) {
                Some(roots) => {
                    for r in roots {
                        self.emit(r, parent);
                    }
                }
                None => {
                    self.b.n_unexpanded += 1;
                    let sp = self.span(i);
                    self.b.push(kd, a.flags(i), a.payload[i], parent, sp);
                }
            }
            return;
        }
        if (k::MOD..=k::MACRO2).contains(&kd) && kd != k::FILE {
            self.b.n_items += 1;
            return;
        }
        // `m!(..);` as a statement: the expansion is a list of statements that replaces this statement.
        if matches!(kd, k::STMT_SEMI | k::STMT_EXPR) {
            let inner: Vec<usize> = a.children(i).filter(|&c| a.kind(c) != k::ATTR).collect();
            if inner.len() == 1 && a.kind(inner[0]) == xk::E_MACRO {
                if let Some(roots) = self.exp_roots(inner[0]) {
                    if roots.iter().all(|&r| is_stmt(a.kind(r))) {
                        let before = self.b.len();
                        for r in roots {
                            self.emit(r, parent);
                        }
                        // The last statement of a `m!(..);` is a statement with a semicolon.
                        if kd == k::STMT_SEMI {
                            let mut last = None;
                            let mut c = before as u32;
                            while (c as usize) < self.b.len() {
                                if self.b.parent[c as usize] == parent {
                                    last = Some(c);
                                }
                                c += self.b.size[c as usize];
                            }
                            if let Some(l) = last {
                                if self.b.kind[l as usize] == k::STMT_EXPR {
                                    self.b.kind[l as usize] = k::STMT_SEMI;
                                }
                            }
                        }
                        return;
                    }
                }
            }
        }
        let sp = self.span(i);
        let mut pl = a.payload[i];
        if kd == k::PATH_SEG && pl == concorde_expand::tok::DOLLAR_CRATE {
            let ctx = ex.toks.ctx[a.tok_lo[i] as usize];
            let c = ex.hyg.dollar_crate_macro(ctx).map_or(0, |m| ex.macros[m as usize].crate_id as u32);
            pl = concorde_resolve::consts::seg::DOLLAR | c;
        }
        let me = self.b.push(kd, a.flags(i), pl, parent, sp);
        self.b.tok[me as usize] = a.tok_lo[i];
        if kd == k::E_TUPLE_FIELD {
            let tok = a.payload[i];
            let t = &ex.toks;
            let txt = String::from_utf8_lossy(ex.src.text(t.lo[tok as usize], t.hi[tok as usize])).to_string();
            let fl = a.flags(i);
            let part = if let Some((x, y)) = txt.split_once('.') {
                if fl & k::F_TF_SECOND != 0 { y } else { x }
            } else {
                &txt[..]
            };
            self.b.litval[me as usize] =
                part.trim_end_matches(|c: char| !c.is_ascii_digit()).parse().unwrap_or(u64::MAX);
        }
        if kd == k::PAT_LIT {
            let mut t = a.tok_lo[i];
            if ex.toks.kind[t as usize] == 12 {
                t += 1;
            }
            let (c, s) = self.lit_class(t);
            self.b.lit[me as usize] = c;
            self.b.suffix[me as usize] = s;
        }
        if kd == k::E_LIT {
            let (c, s) = self.lit_class(a.payload[i]);
            self.b.lit[me as usize] = c;
            self.b.suffix[me as usize] = s;
            if c == lit::INT {
                self.b.litval[me as usize] = self.int_value(a.payload[i]);
            }
        }
        let kids: Vec<usize> = a.children(i).collect();
        for c in kids {
            self.emit(c, me);
        }
        self.b.size[me as usize] = self.b.len() as u32 - me;
    }
}

/// Flattens one function: a synthetic `FN` root with the parameters (patterns only) and the body block.
pub fn flatten_fn(ex: &Expander, fnode: u32, leaf: u32, def: u32) -> Option<Body> {
    let root = *ex.body_root.get(&leaf)?;
    let mut f = Flattener { ex, b: Body { def, ..Default::default() } };
    let a = &ex.arena;
    let sp = f.span(fnode as usize);
    f.b.push(k::FN, 0, a.payload[fnode as usize], NONE, sp);
    if let Some(ps) = a.children(fnode as usize).find(|&c| a.kind(c) == k::PARAMS) {
        let psp = f.span(ps);
        let pn = f.b.push(k::PARAMS, 0, NONE, 0, psp);
        let params: Vec<usize> = a.children(ps).collect();
        for p in params {
            if a.kind(p) == k::SELF_PARAM {
                let s = f.span(p);
                f.b.push(k::SELF_PARAM, a.flags(p), a.payload[p], pn, s);
            } else {
                let s = f.span(p);
                let me = f.b.push(k::PARAM, a.flags(p), NONE, pn, s);
                if let Some(pat) = a.children(p).find(|&c| (k::PAT_WILD..=k::PAT_CONST).contains(&a.kind(c))) {
                    f.emit(pat, me);
                }
                f.b.size[me as usize] = f.b.len() as u32 - me;
            }
        }
        f.b.size[pn as usize] = f.b.len() as u32 - pn;
    }
    f.emit(root as usize, 0);
    f.b.size[0] = f.b.len() as u32;
    Some(f.b)
}
