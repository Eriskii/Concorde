//! A small integer constant evaluator for discriminant expressions (`1 << 5`, `-3`, `0x10 + 2`, `(1 << 3) | 1`,
//! `!0 as u8`, `u64::MAX as i128 + 1`), over lexer token texts. A name or path (`FOO`, `Foo::X`) is the caller's
//! (`eval_with`). Anything else (calls, blocks, other casts) is `None`: that needs const eval.

pub fn eval(toks: &[String]) -> Option<i128> {
    eval_with(toks, &|_: &str| None)
}

/// `eval` with `name` giving the value of an identifier or path (`FOO`, `Foo::X`: a const item of the enum's module, a
/// variant of another enum).
pub fn eval_with(toks: &[String], name: &dyn Fn(&str) -> Option<i128>) -> Option<i128> {
    eval_opts(toks, name, false)
}

/// Like [`eval_with`], with wrapping `+`/`-`/`*`/unary `-` (for pattern-type range bounds).
pub(crate) fn eval_wrapping(toks: &[String], name: &dyn Fn(&str) -> Option<i128>) -> Option<i128> {
    eval_opts(toks, name, true)
}

fn eval_opts(toks: &[String], name: &dyn Fn(&str) -> Option<i128>, wrapping: bool) -> Option<i128> {
    // `<<`, `>>` and `::` may arrive as two tokens.
    let mut t: Vec<String> = Vec::new();
    for s in toks {
        match (t.last().map(|x| x.as_str()), s.as_str()) {
            (Some("<"), "<") => *t.last_mut().unwrap() = "<<".into(),
            (Some(">"), ">") => *t.last_mut().unwrap() = ">>".into(),
            (Some(":"), ":") => *t.last_mut().unwrap() = "::".into(),
            _ => t.push(s.clone()),
        }
    }
    let mut p = P { t: &t, i: 0, depth: 0, name, wrapping };
    let v = p.expr(0)?;
    (p.i == t.len()).then_some(v)
}

const MAX_DEPTH: usize = 256;

struct P<'a> {
    t: &'a [String],
    i: usize,
    depth: usize,
    name: &'a dyn Fn(&str) -> Option<i128>,
    wrapping: bool,
}

/// Binding power of a binary operator.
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
        if self.depth >= MAX_DEPTH {
            return None;
        }
        self.depth += 1;
        let res = (|| {
            let mut lhs = self.cast()?;
            while let Some(op) = self.peek().map(str::to_string) {
                let Some(pr) = prec(&op).filter(|&p| p >= min) else { break };
                self.i += 1;
                let rhs = self.expr(pr + 1)?;
                lhs = match op.as_str() {
                    "|" => lhs | rhs,
                    "^" => lhs ^ rhs,
                    "&" => lhs & rhs,
                    "<<" => lhs.checked_shl(u32::try_from(rhs).ok()?)?,
                    ">>" => lhs.checked_shr(u32::try_from(rhs).ok()?)?,
                    "+" if self.wrapping => lhs.wrapping_add(rhs),
                    "-" if self.wrapping => lhs.wrapping_sub(rhs),
                    "*" if self.wrapping => lhs.wrapping_mul(rhs),
                    "+" => lhs.checked_add(rhs)?,
                    "-" => lhs.checked_sub(rhs)?,
                    "*" => lhs.checked_mul(rhs)?,
                    "/" => lhs.checked_div(rhs)?,
                    _ => lhs.checked_rem(rhs)?,
                };
            }
            Some(lhs)
        })();
        self.depth -= 1;
        res
    }

    /// A unary expression and its casts: `x as T` keeps the bits of integer type `T` (`!0 as u8` is 255, `-1 as u8`
    /// 255); a cast to another type is `None`.
    fn cast(&mut self) -> Option<i128> {
        let mut v = self.unary()?;
        while self.peek() == Some("as") {
            v = cast_int(v, self.t.get(self.i + 1)?)?;
            self.i += 2;
        }
        Some(v)
    }

    fn unary(&mut self) -> Option<i128> {
        if self.depth >= MAX_DEPTH {
            return None;
        }
        self.depth += 1;
        let res = match self.peek() {
            Some("-") => {
                self.i += 1;
                self.unary().and_then(|v| if self.wrapping { Some(v.wrapping_neg()) } else { v.checked_neg() })
            }
            Some("!") => {
                self.i += 1;
                self.unary().map(|v| !v)
            }
            _ => self.postfix(),
        };
        self.depth -= 1;
        res
    }

    /// Postfix integer `const fn` methods (`.pow(e)`, `.div_ceil(e)`, `.min(e)`, `.max(e)`, `.ilog2()`,
    /// `.next_power_of_two()`, `.abs()`, `.div_euclid(e)`, `.rem_euclid(e)`), binding tighter than unary `-`/`!`
    /// and `as` casts just as in Rust.
    fn postfix(&mut self) -> Option<i128> {
        let mut v = self.primary()?;
        while self.peek() == Some(".") {
            let method = self.t.get(self.i + 1)?.as_str();
            if self.t.get(self.i + 2).map(String::as_str) != Some("(") {
                return None;
            }
            self.i += 3;
            v = match method {
                "ilog2" => {
                    if self.peek() != Some(")") || v <= 0 {
                        return None;
                    }
                    self.i += 1;
                    v.ilog2() as i128
                }
                "next_power_of_two" => {
                    if self.peek() != Some(")") || v < 0 {
                        return None;
                    }
                    self.i += 1;
                    i128::try_from((v as u128).checked_next_power_of_two()?).ok()?
                }
                "abs" => {
                    if self.peek() != Some(")") {
                        return None;
                    }
                    self.i += 1;
                    if self.wrapping { v.wrapping_abs() } else { v.checked_abs()? }
                }
                "pow" | "div_ceil" | "min" | "max" | "div_euclid" | "rem_euclid" => {
                    let arg = self.expr(0)?;
                    if self.peek() != Some(")") {
                        return None;
                    }
                    self.i += 1;
                    match method {
                        "pow" => {
                            let exp = u32::try_from(arg).ok()?;
                            if self.wrapping { v.wrapping_pow(exp) } else { v.checked_pow(exp)? }
                        }
                        "div_ceil" => {
                            let q = v.checked_div(arg)?;
                            let r = v.checked_rem(arg)?;
                            if r != 0 && (v ^ arg) >= 0 { q.checked_add(1)? } else { q }
                        }
                        "min" => v.min(arg),
                        "max" => v.max(arg),
                        "div_euclid" => v.checked_div_euclid(arg)?,
                        _ => v.checked_rem_euclid(arg)?,
                    }
                }
                _ => return None,
            };
        }
        Some(v)
    }

    fn primary(&mut self) -> Option<i128> {
        match self.peek() {
            Some("(") => {
                self.i += 1;
                let v = self.expr(0)?;
                if self.peek() != Some(")") {
                    return None;
                }
                self.i += 1;
                Some(v)
            }
            Some(s) => {
                if let Some(v) = literal(s) {
                    self.i += 1;
                    Some(v)
                } else if !s.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_') {
                    None
                } else {
                    // A path: `NAME`, `Foo::X`, or a primitive type's `MAX` / `MIN` / `BITS`.
                    let mut path = s.to_string();
                    self.i += 1;
                    while self.peek() == Some("::")
                        && self
                            .t
                            .get(self.i + 1)
                            .is_some_and(|n| n.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_'))
                    {
                        path.push_str("::");
                        path.push_str(&self.t[self.i + 1]);
                        self.i += 2;
                    }
                    if let Some((ty, item)) = path.split_once("::")
                        && let Some(v) = prim_const(ty, item)
                    {
                        Some(v)
                    } else {
                        (self.name)(&path)
                    }
                }
            }
            None => None,
        }
    }
}

/// `MAX` / `MIN` / `BITS` of an integer type or `char`.
pub(crate) fn prim_const(ty: &str, item: &str) -> Option<i128> {
    if ty == "char" {
        return match item {
            "MAX" => Some(0x10_FFFF),
            "MIN" => Some(0),
            _ => None,
        };
    }
    let (bits, signed) = int_type(ty)?;
    match item {
        "MAX" if signed => Some(((1u128 << (bits - 1)) - 1) as i128),
        "MAX" => Some((u128::MAX >> (128 - bits)) as i128),
        "MIN" if signed => Some(i128::MIN >> (128 - bits)),
        "MIN" => Some(0),
        "BITS" => Some(bits as i128),
        _ => None,
    }
}

/// Integer `as` cast: truncates or sign-extends `v` to the named integer type (`u8`..`u128`, `i8`..`i128`, `usize`,
/// `isize`).
pub fn cast_int(v: i128, ty: &str) -> Option<i128> {
    let (bits, signed) = int_type(ty)?;
    Some(wrap(v, bits, signed))
}

/// Width and signedness of an integer type name (`usize` and `isize`: 64 bits).
fn int_type(t: &str) -> Option<(u32, bool)> {
    let signed = t.starts_with('i');
    let bits = match t.strip_prefix(['i', 'u'])? {
        "8" => 8,
        "16" => 16,
        "32" => 32,
        "64" | "size" => 64,
        "128" => 128,
        _ => return None,
    };
    Some((bits, signed))
}

/// `v` as an integer of `bits` bits: the low bits, sign-extended if `signed`.
fn wrap(v: i128, bits: u32, signed: bool) -> i128 {
    if bits >= 128 {
        return v;
    }
    let low = (v as u128) & ((1u128 << bits) - 1);
    if signed && low >> (bits - 1) & 1 == 1 { (low | !((1u128 << bits) - 1)) as i128 } else { low as i128 }
}

/// Integer literal (`_` separators, `0x`/`0b`/`0o`, optional integer suffix) or char literal (`'a'`, `'\u{..}'`).
pub(crate) fn literal(s: &str) -> Option<i128> {
    if let Some(body) = s.strip_prefix('\'').and_then(|b| b.strip_suffix('\'')) {
        let c = match body.strip_prefix("\\u{").and_then(|h| h.strip_suffix('}')) {
            Some(hex) => u32::from_str_radix(&hex.replace('_', ""), 16).ok()?,
            None => match body {
                "\\n" => 10,
                "\\r" => 13,
                "\\t" => 9,
                "\\0" => 0,
                "\\\\" => 92,
                "\\'" => 39,
                _ => {
                    let mut it = body.chars();
                    let c = it.next()?;
                    if it.next().is_some() {
                        return None;
                    }
                    c as u32
                }
            },
        };
        return Some(c as i128);
    }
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
    u128::from_str_radix(&digits, radix).ok().map(|v| v as i128)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(s: &str) -> Option<i128> {
        let toks: Vec<String> = s.split_whitespace().map(str::to_string).collect();
        eval_with(&toks, &|n| (n == "Foo::X").then_some(42))
    }

    #[test]
    fn casts_paths_and_limits() {
        assert_eq!(ev("1 << 5"), Some(32));
        assert_eq!(ev("! 0 as u8"), Some(255));
        assert_eq!(ev("- 1 as u8"), Some(255));
        assert_eq!(ev("- 1_i8"), Some(-1));
        assert_eq!(ev("u64 :: MAX as i128 + 1"), Some(1 << 64));
        assert_eq!(ev("i8 :: MIN"), Some(-128));
        assert_eq!(ev("i8 :: MAX"), Some(127));
        assert_eq!(ev("i128 :: MIN"), Some(i128::MIN));
        assert_eq!(ev("i128 :: MAX"), Some(i128::MAX));
        assert_eq!(ev("u128 :: MAX").map(|v| v as u128), Some(u128::MAX));
        assert_eq!(ev("Foo :: X as isize - 3"), Some(39));
        assert_eq!(ev("0x1FFF0u32 | ( Foo :: X as u32 )"), Some(0x1FFF0 | 42));
        assert_eq!(ev("300 as u8"), Some(44));
        assert_eq!(ev("Bar :: Y"), None);
        assert_eq!(ev("1 as f32"), None);
    }

    #[test]
    fn deep_nesting_returns_none_without_stack_overflow() {
        let mut parens = Vec::with_capacity(2_001);
        for _ in 0..1_000 {
            parens.push("(".to_string());
        }
        parens.push("1".to_string());
        for _ in 0..1_000 {
            parens.push(")".to_string());
        }
        assert_eq!(eval_with(&parens, &|_| None), None);

        let mut unary = Vec::with_capacity(1_001);
        for _ in 0..1_000 {
            unary.push("-".to_string());
        }
        unary.push("1".to_string());
        assert_eq!(eval_with(&unary, &|_| None), None);

        // Shallow nesting well within MAX_DEPTH still evaluates normally.
        let mut shallow = Vec::new();
        for _ in 0..32 {
            shallow.push("(".to_string());
        }
        shallow.push("7".to_string());
        for _ in 0..32 {
            shallow.push(")".to_string());
        }
        assert_eq!(eval_with(&shallow, &|_| None), Some(7));
    }

    #[test]
    fn i128_min_and_overflow_edges_never_panic() {
        let ev_wrap = |s: &str| {
            let toks: Vec<String> = s.split_whitespace().map(str::to_string).collect();
            eval_wrapping(&toks, &|_| None)
        };
        assert_eq!(ev("- i128 :: MIN"), None);
        assert_eq!(ev("i128 :: MIN / - 1"), None);
        assert_eq!(ev("i128 :: MIN % - 1"), None);
        assert_eq!(ev("i128 :: MIN - 1"), None);
        assert_eq!(ev("i128 :: MAX + 1"), None);
        assert_eq!(ev("1 << 128"), None);
        assert_eq!(ev("i128 :: MIN as i128"), Some(i128::MIN));
        assert_eq!(cast_int(-1, "u8"), Some(255));
        assert_eq!(cast_int(255, "i8"), Some(-1));
        assert_eq!(cast_int(0x1_0000_0000, "u32"), Some(0));
        assert_eq!(cast_int(1, "f32"), None);
        assert_eq!(ev_wrap("- i128 :: MIN"), Some(i128::MIN));
        assert_eq!(ev_wrap("- 170141183460469231731687303715884105728"), Some(i128::MIN));
        assert_eq!(ev_wrap("i128 :: MIN - 1"), Some(i128::MAX));
        assert_eq!(ev_wrap("i128 :: MAX + 1"), Some(i128::MIN));
    }

    #[test]
    fn postfix_integer_methods() {
        let ev_env = |s: &str| {
            let toks: Vec<String> = s.split_whitespace().map(str::to_string).collect();
            eval_with(&toks, &|n| match n {
                "HASH_SHIFT" => Some(5),
                "HASH_WIDTH" => Some(32),
                _ => None,
            })
        };
        assert_eq!(ev_env("2_usize . pow ( HASH_SHIFT as u32 )"), Some(32));
        assert_eq!(ev_env("HASH_WIDTH . div_ceil ( HASH_SHIFT ) + 1"), Some(8));
        assert_eq!(ev_env("- 2_i32 . pow ( 3 )"), Some(-8));
        assert_eq!(ev_env("( - 2_i32 ) . pow ( 3 )"), Some(-8));
        assert_eq!(ev_env("( - 2_i32 ) . abs ( ) . pow ( 4 )"), Some(16));
        assert_eq!(ev_env("19_usize . next_power_of_two ( ) . ilog2 ( )"), Some(5));
        assert_eq!(ev_env("32 . min ( 10 ) + 4 . max ( 9 )"), Some(19));
        assert_eq!(ev_env("2 . pow ( 128 )"), None);
        assert_eq!(ev_env("32 . div_ceil ( 0 )"), None);
        assert_eq!(ev_env("0 . ilog2 ( )"), None);
        assert_eq!(ev_env("2 . unknown ( 3 )"), None);
    }
}
