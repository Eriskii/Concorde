#![allow(unused)]

// Recursive-descent arithmetic expression parser & evaluator over `&str`.
// Exercises: Result<i64, i64>, `?` try operator, Option<i64>, `if let`, `match`,
// `&mut self` methods, `&[u8]` slices, tuples, and byte char literals.

struct Parser {
    pos: usize,
    len: usize,
}

impl Parser {
    fn new(len: usize) -> Self {
        Self { pos: 0, len: len }
    }

    fn skip_ws(&mut self, src: &[u8]) {
        while self.pos < self.len {
            let b = src[self.pos];
            if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self, src: &[u8]) -> Option<u8> {
        if self.pos < self.len { Option::<u8>::Some(src[self.pos]) } else { Option::<u8>::None }
    }

    fn parse_expr(&mut self, src: &[u8]) -> Result<i64, i64> {
        let mut lhs = self.parse_term(src)?;
        loop {
            self.skip_ws(src);
            if let Option::<u8>::Some(ch) = self.peek(src) {
                if ch == b'+' {
                    self.pos += 1;
                    let rhs = self.parse_term(src)?;
                    lhs = lhs + rhs;
                } else if ch == b'-' {
                    self.pos += 1;
                    let rhs = self.parse_term(src)?;
                    lhs = lhs - rhs;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        Result::<i64, i64>::Ok(lhs)
    }

    fn parse_term(&mut self, src: &[u8]) -> Result<i64, i64> {
        let mut lhs = self.parse_unary(src)?;
        loop {
            self.skip_ws(src);
            if let Option::<u8>::Some(ch) = self.peek(src) {
                if ch == b'*' {
                    self.pos += 1;
                    let rhs = self.parse_unary(src)?;
                    lhs = lhs * rhs;
                } else if ch == b'/' {
                    self.pos += 1;
                    let rhs = self.parse_unary(src)?;
                    if rhs == 0 {
                        return Result::<i64, i64>::Err(100);
                    }
                    lhs = lhs / rhs;
                } else if ch == b'%' {
                    self.pos += 1;
                    let rhs = self.parse_unary(src)?;
                    if rhs == 0 {
                        return Result::<i64, i64>::Err(101);
                    }
                    lhs = lhs % rhs;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        Result::<i64, i64>::Ok(lhs)
    }

    fn parse_unary(&mut self, src: &[u8]) -> Result<i64, i64> {
        self.skip_ws(src);
        if let Option::<u8>::Some(ch) = self.peek(src) {
            if ch == b'-' {
                self.pos += 1;
                let v = self.parse_unary(src)?;
                return Result::<i64, i64>::Ok(-v);
            }
            if ch == b'+' {
                self.pos += 1;
                return self.parse_unary(src);
            }
        }
        self.parse_primary(src)
    }

    fn parse_primary(&mut self, src: &[u8]) -> Result<i64, i64> {
        self.skip_ws(src);
        let ch = match self.peek(src) {
            Option::<u8>::Some(b) => b,
            Option::<u8>::None => return Result::<i64, i64>::Err(200),
        };
        if ch == b'(' {
            self.pos += 1;
            let v = self.parse_expr(src)?;
            self.skip_ws(src);
            if let Option::<u8>::Some(close) = self.peek(src) {
                if close == b')' {
                    self.pos += 1;
                    return Result::<i64, i64>::Ok(v);
                }
            }
            return Result::<i64, i64>::Err(201);
        }
        if ch >= b'0' && ch <= b'9' {
            let mut val: i64 = 0;
            while self.pos < self.len {
                let d = src[self.pos];
                if d >= b'0' && d <= b'9' {
                    val = val * 10 + ((d - b'0') as i64);
                    self.pos += 1;
                } else {
                    break;
                }
            }
            return Result::<i64, i64>::Ok(val);
        }
        Result::<i64, i64>::Err(202)
    }
}

fn eval(expr: &str) -> Result<i64, i64> {
    let bytes = expr.as_bytes();
    let mut p = Parser::new(bytes.len());
    let val = p.parse_expr(bytes)?;
    p.skip_ws(bytes);
    if p.pos != p.len {
        return Result::<i64, i64>::Err(203);
    }
    Result::<i64, i64>::Ok(val)
}

fn eval_pair(a: &str, b: &str) -> Result<(i64, i64), i64> {
    let va = eval(a)?;
    let vb = eval(b)?;
    Result::<(i64, i64), i64>::Ok((va, vb))
}

fn main() {
    let r1 = eval("1 + 2 * 3 + (4 * 5 - 6) / 7").unwrap();
    let r2 = eval("-(10 + 20) * (3 - 8) + 100 % 7").unwrap();
    let r3 = eval("(((((42))))) + -(-7) * 6").unwrap();
    assert_eq!(r1, 9);
    assert_eq!(r2, 152);
    assert_eq!(r3, 84);

    let e_div0 = eval("10 / (5 - 5)");
    assert!(e_div0.is_err());
    let code_div0 = e_div0.unwrap_err();
    assert_eq!(code_div0, 100);

    let e_paren = eval("(1 + 2 * 3");
    assert!(e_paren.is_err());
    let code_paren = e_paren.unwrap_err();
    assert_eq!(code_paren, 201);

    let e_trail = eval("1 + 2 )");
    assert_eq!(e_trail.unwrap_err(), 203);

    let pair = eval_pair("6 * 7", "100 - 1").unwrap();
    let (pa, pb) = pair;
    assert_eq!(pa, 42);
    assert_eq!(pb, 99);

    let fallback = eval("bad").unwrap_or(-1);
    assert_eq!(fallback, -1);

    println!("r1={} r2={} r3={}", r1, r2, r3);
    println!("errs={} {} {} fallback={}", code_div0, code_paren, 203, fallback);
    println!("pair={} {}", pa, pb);
}
