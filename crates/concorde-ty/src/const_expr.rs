//! A small integer constant evaluator for discriminant expressions (`1 << 5`, `-3`, `0x10 + 2`, `(1 << 3) | 1`),
//! over lexer token texts. Anything else (paths, calls, casts of non-literals) is `None`: that needs const eval.

pub fn eval(toks: &[String]) -> Option<i128> {
    eval_with(toks, &|_: &str| None)
}

/// `eval` with `name` giving the value of a bare identifier (a const item of the enum's module).
pub fn eval_with(toks: &[String], name: &dyn Fn(&str) -> Option<i128>) -> Option<i128> {
    // `<<` and `>>` may arrive as two tokens.
    let mut t: Vec<String> = Vec::new();
    for s in toks {
        match (t.last().map(|x| x.as_str()), s.as_str()) {
            (Some("<"), "<") => *t.last_mut().unwrap() = "<<".into(),
            (Some(">"), ">") => *t.last_mut().unwrap() = ">>".into(),
            _ => t.push(s.clone()),
        }
    }
    let mut p = P { t: &t, i: 0, name };
    let v = p.expr(0)?;
    (p.i == t.len()).then_some(v)
}

struct P<'a> {
    t: &'a [String],
    i: usize,
    name: &'a dyn Fn(&str) -> Option<i128>,
}

fn prec(op: &str) -> Option<u8> {
    Some(match op {
        "|" => 1,
        "^" => 2,
        "&" => 3,
        "<<" | ">>" => 4,
        "+" | "-" => 5,
        "*" | "/" | "%" => 6,
        _ => return None,
    })
}

impl P<'_> {
    fn peek(&self) -> Option<&str> {
        self.t.get(self.i).map(|s| s.as_str())
    }

    fn expr(&mut self, min: u8) -> Option<i128> {
        let mut lhs = self.unary()?;
        while let Some(op) = self.peek().map(str::to_string) {
            if op == "as" {
                // `x as T`: the value is kept (discriminants are checked against the type elsewhere).
                self.i += 2;
                continue;
            }
            let Some(pr) = prec(&op).filter(|&p| p >= min) else { break };
            self.i += 1;
            let rhs = self.expr(pr + 1)?;
            lhs = match op.as_str() {
                "|" => lhs | rhs,
                "^" => lhs ^ rhs,
                "&" => lhs & rhs,
                "<<" => lhs.checked_shl(u32::try_from(rhs).ok()?)?,
                ">>" => lhs.checked_shr(u32::try_from(rhs).ok()?)?,
                "+" => lhs.checked_add(rhs)?,
                "-" => lhs.checked_sub(rhs)?,
                "*" => lhs.checked_mul(rhs)?,
                "/" => lhs.checked_div(rhs)?,
                _ => lhs.checked_rem(rhs)?,
            };
        }
        Some(lhs)
    }

    fn unary(&mut self) -> Option<i128> {
        match self.peek()? {
            "-" => {
                self.i += 1;
                self.unary()?.checked_neg()
            }
            "(" => {
                self.i += 1;
                let v = self.expr(0)?;
                if self.peek()? != ")" {
                    return None;
                }
                self.i += 1;
                Some(v)
            }
            s => {
                let v = match literal(s) {
                    Some(v) => v,
                    None if s.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_') => (self.name)(s)?,
                    None => return None,
                };
                self.i += 1;
                Some(v)
            }
        }
    }
}

fn literal(s: &str) -> Option<i128> {
    let t = s.replace('_', "");
    let (radix, body) = match t.get(..2) {
        Some("0x") => (16, &t[2..]),
        Some("0b") => (2, &t[2..]),
        Some("0o") => (8, &t[2..]),
        _ => (10, &t[..]),
    };
    let digits: String = body.chars().take_while(|c| c.is_digit(radix)).collect();
    // What follows the digits must be a type suffix, or nothing.
    let suffix = &body[digits.len()..];
    let ok = suffix.is_empty()
        || matches!(suffix.trim_start_matches(['i', 'u']), "8" | "16" | "32" | "64" | "128" | "size" | "");
    if digits.is_empty() || !ok {
        return None;
    }
    i128::from_str_radix(&digits, radix).ok()
}
