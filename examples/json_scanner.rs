#![allow(unused)]

// Real-world JSON tokenizer and structural validator over `&str`.
// Exercises: rich enums, struct returns (sret), match expressions, byte slices,
// escape sequence scanning, nested balance checking, and closures.

enum TokKind {
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Colon,
    Comma,
    Str,
    Num,
    True,
    False,
    Null,
    Eof,
    Err,
}

struct JsonTok {
    kind: TokKind,
    start: usize,
    len: usize,
    num: i64,
}

struct JsonLexer {
    pos: usize,
    len: usize,
}

impl JsonLexer {
    fn new(len: usize) -> Self {
        Self { pos: 0, len: len }
    }

    fn skip_ws(&mut self, s: &[u8]) {
        while self.pos < self.len {
            let c = s[self.pos];
            if c == b' ' || c == b'\t' || c == b'\n' || c == b'\r' {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn match_lit(&mut self, s: &[u8], lit: &[u8]) -> bool {
        if self.pos + lit.len() > self.len {
            return false;
        }
        let mut i: usize = 0;
        while i < lit.len() {
            if s[self.pos + i] != lit[i] {
                return false;
            }
            i += 1;
        }
        self.pos += lit.len();
        true
    }

    fn next_tok(&mut self, s: &[u8]) -> JsonTok {
        self.skip_ws(s);
        if self.pos >= self.len {
            return JsonTok { kind: TokKind::Eof, start: self.pos, len: 0, num: 0 };
        }
        let start = self.pos;
        let c = s[self.pos];
        if c == b'{' {
            self.pos += 1;
            return JsonTok { kind: TokKind::LBrace, start: start, len: 1, num: 0 };
        }
        if c == b'}' {
            self.pos += 1;
            return JsonTok { kind: TokKind::RBrace, start: start, len: 1, num: 0 };
        }
        if c == b'[' {
            self.pos += 1;
            return JsonTok { kind: TokKind::LBracket, start: start, len: 1, num: 0 };
        }
        if c == b']' {
            self.pos += 1;
            return JsonTok { kind: TokKind::RBracket, start: start, len: 1, num: 0 };
        }
        if c == b':' {
            self.pos += 1;
            return JsonTok { kind: TokKind::Colon, start: start, len: 1, num: 0 };
        }
        if c == b',' {
            self.pos += 1;
            return JsonTok { kind: TokKind::Comma, start: start, len: 1, num: 0 };
        }

        if c == b'"' {
            self.pos += 1;
            let mut str_hash: i64 = 0;
            while self.pos < self.len {
                let b = s[self.pos];
                if b == b'\\' && self.pos + 1 < self.len {
                    self.pos += 2;
                    str_hash = (str_hash * 31 + (s[self.pos - 1] as i64)) & 0x7FFF_FFFF;
                } else if b == b'"' {
                    self.pos += 1;
                    return JsonTok { kind: TokKind::Str, start: start, len: self.pos - start, num: str_hash };
                } else {
                    str_hash = (str_hash * 31 + (b as i64)) & 0x7FFF_FFFF;
                    self.pos += 1;
                }
            }
            return JsonTok { kind: TokKind::Err, start: start, len: 0, num: -1 };
        }

        if c == b'-' || (c >= b'0' && c <= b'9') {
            let mut neg = false;
            if c == b'-' {
                neg = true;
                self.pos += 1;
            }
            let mut v: i64 = 0;
            while self.pos < self.len {
                let d = s[self.pos];
                if d >= b'0' && d <= b'9' {
                    v = v * 10 + ((d - b'0') as i64);
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if neg {
                v = -v;
            }
            return JsonTok { kind: TokKind::Num, start: start, len: self.pos - start, num: v };
        }

        if c == b't' && self.match_lit(s, "true".as_bytes()) {
            return JsonTok { kind: TokKind::True, start: start, len: 4, num: 1 };
        }
        if c == b'f' && self.match_lit(s, "false".as_bytes()) {
            return JsonTok { kind: TokKind::False, start: start, len: 5, num: 0 };
        }
        if c == b'n' && self.match_lit(s, "null".as_bytes()) {
            return JsonTok { kind: TokKind::Null, start: start, len: 4, num: 0 };
        }

        self.pos += 1;
        JsonTok { kind: TokKind::Err, start: start, len: 1, num: -2 }
    }
}

fn kind_id(k: TokKind) -> i64 {
    match k {
        TokKind::LBrace => 1,
        TokKind::RBrace => 2,
        TokKind::LBracket => 3,
        TokKind::RBracket => 4,
        TokKind::Colon => 5,
        TokKind::Comma => 6,
        TokKind::Str => 7,
        TokKind::Num => 8,
        TokKind::True => 9,
        TokKind::False => 10,
        TokKind::Null => 11,
        TokKind::Eof => 0,
        TokKind::Err => -1,
    }
}

fn main() {
    let doc = "{\"users\":[{\"id\":101,\"name\":\"alice\",\"ok\":true,\"delta\":-42},{\"id\":202,\"name\":\"bob\\\"s\",\"ok\":false,\"delta\":999}],\"meta\":{\"count\":2,\"extra\":null}}";
    let bytes = doc.as_bytes();
    let mut lex = JsonLexer::new(bytes.len());

    let mut tok_count: i64 = 0;
    let mut num_sum: i64 = 0;
    let mut str_count: i64 = 0;
    let mut brace_depth: i64 = 0;
    let mut bracket_depth: i64 = 0;
    let mut max_depth: i64 = 0;
    let mut digest: i64 = 0;

    let mix = |acc: i64, x: i64| -> i64 { ((acc * 131) + x) & 0x7FFF_FFFF };

    loop {
        let t = lex.next_tok(bytes);
        let id = kind_id(t.kind);
        if id == 0 {
            break;
        }
        assert!(id > 0);
        tok_count += 1;
        digest = mix(digest, id * 17 + (t.len as i64));
        if id == 1 {
            brace_depth += 1;
        } else if id == 2 {
            brace_depth -= 1;
        } else if id == 3 {
            bracket_depth += 1;
        } else if id == 4 {
            bracket_depth -= 1;
        } else if id == 7 {
            str_count += 1;
            digest = mix(digest, t.num);
        } else if id == 8 {
            num_sum += t.num;
            digest = mix(digest, t.num & 0xFFFF);
        }

        let d = brace_depth + bracket_depth;
        if d > max_depth {
            max_depth = d;
        }
    }

    assert_eq!(brace_depth, 0);
    assert_eq!(bracket_depth, 0);
    assert_eq!(num_sum, 101 - 42 + 202 + 999 + 2);
    println!("tokens={} strs={} num_sum={} max_depth={}", tok_count, str_count, num_sum, max_depth);
    println!("digest={}", digest);
}
