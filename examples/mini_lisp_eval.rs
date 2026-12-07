//! Milestone 11 real-world Rust gauntlet:
//! An idiomatic Mini-Lisp / S-Expression Lexer, Evaluator & Text Analyzer exercising:
//! - `&str` / `String` / `&[T]` equality (`==`, `!=`) and predicates (`.starts_with`, `.ends_with`, `.contains`)
//! - `u8` / `char` ASCII methods (`is_ascii_digit`, `is_ascii_alphabetic`, `is_ascii_alphanumeric`,
//!   `is_ascii_whitespace`, `is_ascii_hexdigit`, `is_ascii_lowercase`, `is_ascii_uppercase`,
//!   `to_ascii_lowercase`, `to_ascii_uppercase`) and `.min()` / `.max()`
//! - Struct update syntax (`EvalCtx { depth: ctx.depth + 1, ..ctx }`, `EvalCtx { ..ctx }`)
//! - `@` subpattern bindings in `match` (`d @ b'0'..=b'9'`, `t @ Tok { kind: TokKind::Num, .. }`,
//!   `Tok { start: s @ 0..=64, .. }`)
//! - Iterator adapters: `for (i, b) in src.bytes().enumerate()`, `for (i, &x) in v.iter().enumerate()`,
//!   `for x in arr.iter_mut()`, `for (i, x) in (10..15).enumerate()`, plus `Vec::swap` & `Vec::reverse`

#[derive(Copy, Clone, PartialEq)]
enum TokKind {
    LParen,
    RParen,
    Num,
    Sym,
}

#[derive(Copy, Clone)]
struct Tok {
    kind: TokKind,
    start: usize,
    end: usize,
    val: i64,
}

#[derive(Copy, Clone)]
struct EvalCtx {
    x_val: i64,
    y_val: i64,
    depth: i64,
    max_depth: i64,
}

fn classify_ascii(b: u8) -> i64 {
    match b {
        d @ b'0'..=b'9' => 100 + (d - b'0') as i64,
        c @ b'a'..=b'z' => 200 + (c.to_ascii_uppercase() - b'A') as i64,
        c @ b'A'..=b'Z' => 300 + (c.to_ascii_lowercase() - b'a') as i64,
        _ if b.is_ascii_whitespace() => 400,
        _ => 500,
    }
}

fn tokenize_lisp(src: &str, out: &mut [Tok; 64]) -> usize {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut i: usize = 0;
    let mut count: usize = 0;

    while i < n && count < 64 {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'(' {
            out[count] = Tok { kind: TokKind::LParen, start: i, end: i + 1, val: 0 };
            count += 1;
            i += 1;
        } else if b == b')' {
            out[count] = Tok { kind: TokKind::RParen, start: i, end: i + 1, val: 0 };
            count += 1;
            i += 1;
        } else if b.is_ascii_digit() || (b == b'-' && i + 1 < n && bytes[i + 1].is_ascii_digit()) {
            let start = i;
            let mut neg = false;
            if b == b'-' {
                neg = true;
                i += 1;
            }
            let mut num: i64 = 0;
            while i < n && bytes[i].is_ascii_digit() {
                num = num * 10 + (bytes[i] - b'0') as i64;
                i += 1;
            }
            if neg {
                num = -num;
            }
            out[count] = Tok { kind: TokKind::Num, start: start, end: i, val: num };
            count += 1;
        } else {
            let start = i;
            while i < n && !bytes[i].is_ascii_whitespace() && bytes[i] != b'(' && bytes[i] != b')' {
                i += 1;
            }
            out[count] = Tok { kind: TokKind::Sym, start: start, end: i, val: 0 };
            count += 1;
        }
    }
    count
}

fn eval_sexpr(src: &str, toks: &[Tok; 64], count: usize, pos: &mut usize, ctx: EvalCtx) -> i64 {
    if *pos >= count || ctx.depth > ctx.max_depth {
        return 0;
    }
    let tok = toks[*pos];
    *pos += 1;

    match tok {
        t @ Tok { kind: TokKind::Num, .. } => t.val,
        Tok { kind: TokKind::Sym, start: s @ 0..=256, end, .. } => {
            let name = &src[s..end];
            if name == "x" {
                ctx.x_val
            } else if name == "y" {
                ctx.y_val
            } else if name == "depth" {
                ctx.depth
            } else {
                0
            }
        }
        Tok { kind: TokKind::LParen, .. } => {
            let op_tok = toks[*pos];
            *pos += 1;
            let op = &src[op_tok.start..op_tok.end];
            let next_ctx = EvalCtx { depth: ctx.depth + 1, ..ctx };

            if op == "+" {
                let mut acc: i64 = 0;
                while *pos < count && toks[*pos].kind != TokKind::RParen {
                    acc += eval_sexpr(src, toks, count, pos, next_ctx);
                }
                if *pos < count {
                    *pos += 1;
                }
                acc
            } else if op == "*" {
                let mut acc: i64 = 1;
                while *pos < count && toks[*pos].kind != TokKind::RParen {
                    acc *= eval_sexpr(src, toks, count, pos, next_ctx);
                }
                if *pos < count {
                    *pos += 1;
                }
                acc
            } else if op == "-" {
                let first = eval_sexpr(src, toks, count, pos, next_ctx);
                let second = eval_sexpr(src, toks, count, pos, next_ctx);
                if *pos < count {
                    *pos += 1;
                }
                first - second
            } else if op == "min" {
                let a = eval_sexpr(src, toks, count, pos, next_ctx);
                let b = eval_sexpr(src, toks, count, pos, next_ctx);
                if *pos < count {
                    *pos += 1;
                }
                a.min(b)
            } else if op == "max" {
                let a = eval_sexpr(src, toks, count, pos, next_ctx);
                let b = eval_sexpr(src, toks, count, pos, next_ctx);
                if *pos < count {
                    *pos += 1;
                }
                a.max(b)
            } else if op == "letx" {
                let new_x = eval_sexpr(src, toks, count, pos, next_ctx);
                let bound_ctx = EvalCtx { x_val: new_x, ..next_ctx };
                let res = eval_sexpr(src, toks, count, pos, bound_ctx);
                if *pos < count {
                    *pos += 1;
                }
                res
            } else if op == "ifgt" {
                let a = eval_sexpr(src, toks, count, pos, next_ctx);
                let b = eval_sexpr(src, toks, count, pos, next_ctx);
                let then_v = eval_sexpr(src, toks, count, pos, next_ctx);
                let else_v = eval_sexpr(src, toks, count, pos, next_ctx);
                if *pos < count {
                    *pos += 1;
                }
                if a > b { then_v } else { else_v }
            } else {
                0
            }
        }
        _ => 0,
    }
}

fn main() {
    // 1. Mini-Lisp evaluator using &str ==, @ patterns, ASCII methods, struct update syntax
    let prog1 = "(+ (* x 3) (min y 12) (letx (+ x 5) (* x (- y 2))))";
    let prog2 = "(ifgt (max x y) 10 (+ depth (letx 7 (* x y))) -42)";
    let mut toks = [Tok { kind: TokKind::LParen, start: 0, end: 0, val: 0 }; 64];
    let base_ctx = EvalCtx { x_val: 4, y_val: 15, depth: 0, max_depth: 16 };
    let clone_ctx = EvalCtx { ..base_ctx };

    let c1 = tokenize_lisp(prog1, &mut toks);
    let mut p1: usize = 0;
    let r1 = eval_sexpr(prog1, &toks, c1, &mut p1, base_ctx);

    let c2 = tokenize_lisp(prog2, &mut toks);
    let mut p2: usize = 0;
    let r2 = eval_sexpr(prog2, &toks, c2, &mut p2, clone_ctx);
    println!("lisp {} {} {} {}", c1, r1, c2, r2);

    // 2. &str / String / &[T] equality + starts_with / ends_with / contains
    let mut label = String::from("fn_parse_expr");
    let eq_s = if label == "fn_parse_expr" { 1 } else { 0 };
    let ne_s = if label != "other" { 1 } else { 0 };
    let sw = if label.starts_with("fn_") { 1 } else { 0 };
    let ew = if label.ends_with("_expr") { 1 } else { 0 };
    let ct1 = if label.contains("parse") { 1 } else { 0 };
    let ct2 = if label.contains("nope") { 1 } else { 0 };
    let ct_empty = if label.contains("") { 1 } else { 0 };
    label.push_str("_v2");
    let ew2 = if label.ends_with("_v2") { 1 } else { 0 };

    let s_a: [i64; 4] = [10, 20, 30, 40];
    let s_b: [i64; 4] = [10, 20, 30, 40];
    let s_c: [i64; 2] = [10, 20];
    let s_d: [i64; 2] = [30, 40];
    let seq_flags = (if &s_a[..] == &s_b[..] { 1 } else { 0 })
        + (if s_a.starts_with(&s_c) { 2 } else { 0 })
        + (if s_a.ends_with(&s_d) { 4 } else { 0 });
    println!("str_ops {} {} {} {} {} {} {} {} {}", eq_s, ne_s, sw, ew, ct1, ct2, ct_empty, ew2, seq_flags);

    // 3. ASCII byte/char analysis + `.bytes().enumerate()` + `@` patterns
    let sample = "aB3 \t0xF9!";
    let mut ascii_acc: i64 = 0;
    let mut hex_cnt: i64 = 0;
    let mut alnum_cnt: i64 = 0;
    let mut lo_cnt: i64 = 0;
    let mut hi_cnt: i64 = 0;
    for (i, b) in sample.bytes().enumerate() {
        ascii_acc += (i as i64 + 1) * classify_ascii(b);
        if b.is_ascii_hexdigit() {
            hex_cnt += 1;
        }
        if b.is_ascii_alphanumeric() {
            alnum_cnt += 1;
        }
        if b.is_ascii_lowercase() {
            lo_cnt += 1;
        }
        if b.is_ascii_uppercase() {
            hi_cnt += 1;
        }
    }
    println!("ascii {} {} {} {} {}", ascii_acc, hex_cnt, alnum_cnt, lo_cnt, hi_cnt);

    // 4. `.iter()`, `.iter_mut()`, `.enumerate()`, `(a..b).enumerate()`, `Vec::swap` & `Vec::reverse`
    let mut arr = [2i64, 4, 6, 8, 10];
    for x in arr.iter_mut() {
        *x = *x + 1;
    }
    let mut arr_weighted: i64 = 0;
    for (i, &x) in arr.iter().enumerate() {
        arr_weighted += (i as i64) * x;
    }

    let mut v: Vec<i64> = Vec::with_capacity(6);
    for (i, x) in (10..15).enumerate() {
        v.push(x + (i as i64) * 100);
    }
    v.swap(1, 3);
    v.reverse();
    let mut v_weighted: i64 = 0;
    for (i, &x) in v.iter().enumerate() {
        v_weighted += ((i as i64) + 1) * x;
    }
    let fmin = (3.5f64).min(-1.25f64);
    let fmax = (3.5f64).max(9.75f64);
    println!("iters {} {} {}", arr_weighted, v_weighted, ((fmin + fmax) * 100.0) as i64);
}
