// Showcase #17: Real-World HTTP/1.1 Request Parser + Thompson NFA Regex Matcher
// Exercises Milestone 14 language features end-to-end:
//   - Byte string literals `b"..."` & raw byte string literals `br#"..."#`
//   - Top-level `const &[u8] = b"..."` + `match` on `&str` and `&[u8]` (incl. `|` or-patterns & const patterns)
//   - Zero-alloc `.trim()`, `.trim_start()`, `.trim_end()`, `.is_ascii()`, `.as_str()`, `.as_slice()`, `.as_mut_slice()`
//   - Bounds-checked `.split_at(mid)` and `.split_at_mut(mid)` returning `(&str, &str)` / `(&[T], &[T])` / `(&mut [T], &mut [T])`
//   - Sub-slicing `&vec[a..b]`, `&vec[..n]`, `&vec[a..]`, `&vec[..]`, `&mut vec[a..b]`, `&string[a..b]`, `&string[..]`
//   - `#[derive(Default, PartialEq)]` on named structs, nested structs, tuple structs, and unit structs
//   - Structural `==` / `!=` on Tuples, Structs, Payload Enums (`Option`, `Result`, custom AST), and `Vec<T>`

const METHOD_GET: &[u8] = b"GET";
const HTTP_PREFIX: &[u8] = b"HTTP/";

#[derive(Default, PartialEq, Copy, Clone)]
struct Marker;

#[derive(Default, PartialEq, Copy, Clone)]
struct Span(usize, usize);

#[derive(Default, PartialEq, Copy, Clone)]
struct HeaderSummary {
    content_length: i64,
    keep_alive: bool,
    host_span: Span,
    tag: [u8; 4],
}

#[derive(PartialEq, Copy, Clone)]
enum HttpMethod {
    Get,
    Head,
    Post,
    Put,
    Other(u8),
}

#[derive(PartialEq, Copy, Clone)]
enum ParseValue {
    Empty,
    Int(i64),
    Pair(i64, i64),
    Labeled(Span, i64),
}

fn find_byte(s: &[u8], needle: u8) -> Option<usize> {
    let mut i: usize = 0;
    while i < s.len() {
        if s[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn parse_u64_ascii(s: &str) -> Result<i64, i64> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err(1);
    }
    let mut acc: i64 = 0;
    for &b in trimmed.as_bytes() {
        if !b.is_ascii_digit() {
            return Err(2);
        }
        acc = acc * 10 + ((b - b'0') as i64);
    }
    Ok(acc)
}

fn classify_method(m: &[u8]) -> HttpMethod {
    match m {
        METHOD_GET => HttpMethod::Get,
        b"HEAD" => HttpMethod::Head,
        b"POST" => HttpMethod::Post,
        b"PUT" | b"PATCH" => HttpMethod::Put,
        _ => HttpMethod::Other(if m.is_empty() { 0 } else { m[0] }),
    }
}

fn classify_route(path: &str) -> i64 {
    match path {
        "/" | "/index.html" => 100,
        "/api/v1/items" => 200,
        "/health" => 204,
        _ => 404,
    }
}

// =============================================================================
// Thompson-style NFA Regex Matcher supporting:
//   literal bytes, `.` (any), `*` (0+), `+` (1+), `?` (0/1), `\d` (digit), `\w` (alnum/_)
// =============================================================================
const OP_LIT: i64 = 1;
const OP_ANY: i64 = 2;
const OP_DIGIT: i64 = 3;
const OP_WORD: i64 = 4;
const OP_SPLIT: i64 = 5;
const OP_JMP: i64 = 6;
const OP_MATCH: i64 = 7;

#[derive(Default, Copy, Clone, PartialEq)]
struct NfaProg {
    ops: [i64; 32],
    arg1: [i64; 32],
    arg2: [i64; 32],
    len: usize,
}

fn compile_regex(pat: &[u8]) -> NfaProg {
    let mut prog = NfaProg::default();
    let mut i: usize = 0;
    while i < pat.len() {
        let mut op = OP_LIT;
        let mut ch: i64 = pat[i] as i64;
        i += 1;
        if ch == (b'.' as i64) {
            op = OP_ANY;
            ch = 0;
        } else if ch == (b'\\' as i64) && i < pat.len() {
            let esc = pat[i];
            i += 1;
            if esc == b'd' {
                op = OP_DIGIT;
                ch = 0;
            } else if esc == b'w' {
                op = OP_WORD;
                ch = 0;
            } else {
                op = OP_LIT;
                ch = esc as i64;
            }
        }
        let mut quant: u8 = 0;
        if i < pat.len() && (pat[i] == b'*' || pat[i] == b'+' || pat[i] == b'?') {
            quant = pat[i];
            i += 1;
        }
        let base = prog.len;
        if quant == 0 {
            prog.ops[base] = op;
            prog.arg1[base] = ch;
            prog.len = base + 1;
        } else if quant == b'*' {
            // base: SPLIT (base+1, base+3); base+1: atom; base+2: JMP base
            prog.ops[base] = OP_SPLIT;
            prog.arg1[base] = (base + 1) as i64;
            prog.arg2[base] = (base + 3) as i64;
            prog.ops[base + 1] = op;
            prog.arg1[base + 1] = ch;
            prog.ops[base + 2] = OP_JMP;
            prog.arg1[base + 2] = base as i64;
            prog.len = base + 3;
        } else if quant == b'+' {
            // base: atom; base+1: SPLIT (base, base+2)
            prog.ops[base] = op;
            prog.arg1[base] = ch;
            prog.ops[base + 1] = OP_SPLIT;
            prog.arg1[base + 1] = base as i64;
            prog.arg2[base + 1] = (base + 2) as i64;
            prog.len = base + 2;
        } else {
            // `?`: base: SPLIT (base+1, base+2); base+1: atom
            prog.ops[base] = OP_SPLIT;
            prog.arg1[base] = (base + 1) as i64;
            prog.arg2[base] = (base + 2) as i64;
            prog.ops[base + 1] = op;
            prog.arg1[base + 1] = ch;
            prog.len = base + 2;
        }
    }
    let end = prog.len;
    prog.ops[end] = OP_MATCH;
    prog.len = end + 1;
    prog
}

fn add_epsilon_state(prog: &NfaProg, states: &mut [i64; 32], pc: usize) {
    if pc >= prog.len || states[pc] != 0 {
        return;
    }
    // Iterative DFS stack for epsilon closure (SPLIT / JMP)
    let mut stack = [0usize; 32];
    let mut sp: usize = 1;
    stack[0] = pc;
    while sp > 0 {
        sp -= 1;
        let cur = stack[sp];
        if cur >= prog.len || states[cur] != 0 {
            continue;
        }
        states[cur] = 1;
        let op = prog.ops[cur];
        if op == OP_JMP {
            stack[sp] = prog.arg1[cur] as usize;
            sp += 1;
        } else if op == OP_SPLIT {
            stack[sp] = prog.arg2[cur] as usize;
            sp += 1;
            stack[sp] = prog.arg1[cur] as usize;
            sp += 1;
        }
    }
}

fn nfa_full_match(prog: &NfaProg, text: &[u8]) -> bool {
    let mut cur = [0i64; 32];
    let mut nxt = [0i64; 32];
    add_epsilon_state(prog, &mut cur, 0);

    for &b in text {
        nxt.fill(0);
        let mut pc: usize = 0;
        while pc < prog.len {
            if cur[pc] != 0 {
                let op = prog.ops[pc];
                let hit = if op == OP_LIT {
                    (b as i64) == prog.arg1[pc]
                } else if op == OP_ANY {
                    true
                } else if op == OP_DIGIT {
                    b.is_ascii_digit()
                } else if op == OP_WORD {
                    b.is_ascii_alphanumeric() || b == b'_'
                } else {
                    false
                };
                if hit {
                    add_epsilon_state(prog, &mut nxt, pc + 1);
                }
            }
            pc += 1;
        }
        let mut k: usize = 0;
        while k < prog.len {
            cur[k] = nxt[k];
            k += 1;
        }
    }
    cur[prog.len - 1] != 0
}

fn main() {
    // 1. Byte strings, raw byte strings, and HTTP/1.1 request line parsing
    let raw_req = br#"GET /api/v1/items HTTP/1.1"#;
    let raw_trimmed_line = "   \t GET /api/v1/items HTTP/1.1 \r\n ";
    let clean = raw_trimmed_line.trim();
    assert_eq!(clean.as_bytes() == raw_req, true);
    assert_eq!(clean.is_ascii(), true);
    assert_eq!(raw_req.is_ascii(), true);
    assert_eq!(b"hello\xff".is_ascii(), false);
    assert_eq!("café".is_ascii(), false);

    // Split request line via `.split_at()`
    let sp1 = find_byte(clean.as_bytes(), b' ').unwrap();
    let (method_str, rest1) = clean.split_at(sp1);
    let rest1 = rest1.trim_start();
    let sp2 = find_byte(rest1.as_bytes(), b' ').unwrap();
    let (path_str, ver_raw) = rest1.split_at(sp2);
    let ver_str = ver_raw.trim_start();

    let method = classify_method(method_str.as_bytes());
    let route_code = classify_route(path_str);
    let has_http = ver_str.as_bytes().starts_with(HTTP_PREFIX);
    assert_eq!(method == HttpMethod::Get, true);
    assert_eq!(method != HttpMethod::Post, true);
    assert_eq!(classify_method(b"PATCH") == HttpMethod::Put, true);
    assert_eq!(classify_method(b"DELETE") == HttpMethod::Other(b'D'), true);
    assert_eq!(classify_method(b"DELETE") == HttpMethod::Other(b'X'), false);
    assert_eq!(route_code, 200);
    assert_eq!(has_http, true);

    // 2. String & Vec ergonomics: trim_end, as_str, sub-slicing `&string[a..b]` and `&vec[a..b]`, as_slice, as_mut_slice, split_at_mut
    let mut header_val = String::from("  Content-Length:   12345 \t\r\n");
    let hdr_trimmed = header_val.trim();
    assert_eq!(hdr_trimmed.is_ascii(), true);
    let colon = find_byte(hdr_trimmed.as_bytes(), b':').unwrap();
    let (hname, hval_with_colon) = hdr_trimmed.split_at(colon);
    let (_, hval_raw) = hval_with_colon.split_at(1);
    let parsed_len = parse_u64_ascii(hval_raw.trim());
    assert_eq!(hname, "Content-Length");
    assert_eq!(header_val.as_str().trim(), hdr_trimmed);
    assert_eq!(parsed_len == Ok(12345), true);
    assert_eq!(parsed_len == Ok(99999), false);
    assert_eq!(parsed_len != Err(1), true);
    assert_eq!(parse_u64_ascii("   ") == Err(1), true);
    assert_eq!(parse_u64_ascii("12x") == Err(2), true);

    // String sub-slicing `&string[a..b]`, `&string[..n]`, `&string[a..]`, `&string[..]`
    assert_eq!(&header_val[2..16], "Content-Length");
    assert_eq!(&header_val[..2], "  ");
    assert_eq!(header_val.trim_end().ends_with("12345"), true);
    header_val.clear();
    assert_eq!(header_val == String::default(), true);

    // Vec sub-slicing, as_slice, as_mut_slice, split_at, split_at_mut, and Vec `==`/`!=`
    let mut nums: Vec<i64> = vec![10, 20, 30, 40, 50, 60];
    assert_eq!(&nums[1..4] == [20, 30, 40], true);
    assert_eq!(&nums[..2] == [10, 20], true);
    assert_eq!(&nums[4..] == [50, 60], true);
    assert_eq!(&nums[..] == nums, true);
    assert_eq!(nums == [10, 20, 30, 40, 50, 60], true);
    assert_eq!(nums != [10, 20, 30, 40, 50, 61], true);

    {
        let mid_mut = &mut nums[2..5];
        mid_mut.reverse();
    }
    assert_eq!(nums == vec![10, 20, 50, 40, 30, 60], true);

    {
        let (left, right) = nums.as_mut_slice().split_at_mut(3);
        left[0] += 5;
        right[2] += 7;
    }
    assert_eq!(nums.as_slice() == [15, 20, 50, 40, 30, 67], true);

    let (va, vb) = nums.split_at(2);
    assert_eq!(va == [15, 20], true);
    assert_eq!(vb == [50, 40, 30, 67], true);

    // Vec<u8> compared against byte string literal `b"..."`
    let mut vbytes: Vec<u8> = Vec::default();
    vbytes.push(b'H');
    vbytes.push(b'T');
    vbytes.push(b'T');
    vbytes.push(b'P');
    assert_eq!(vbytes == b"HTTP", true);
    assert_eq!(vbytes != b"FTP", true);

    // 3. #[derive(Default)] + Structural `==` / `!=` on structs, tuples, Option, Result, custom enums
    let m1 = Marker::default();
    let m2 = Marker;
    assert_eq!(m1 == m2, true);
    assert_eq!(m1 != m2, false);

    let mut hs = HeaderSummary::default();
    assert_eq!(hs == HeaderSummary::default(), true);
    assert_eq!(hs.host_span == Span::default(), true);
    assert_eq!(hs.tag == [0u8; 4], true);
    hs.content_length = 12345;
    hs.keep_alive = true;
    hs.host_span = Span(4, 15);
    hs.tag = [b'O', b'K', b'!', b'1'];
    let hs2 = HeaderSummary {
        content_length: 12345,
        keep_alive: true,
        host_span: Span(4, 15),
        tag: [b'O', b'K', b'!', b'1'],
    };
    let hs3 = HeaderSummary {
        content_length: 12345,
        keep_alive: true,
        host_span: Span(4, 16),
        tag: [b'O', b'K', b'!', b'1'],
    };
    assert_eq!(hs == hs2, true);
    assert_eq!(&hs == &hs2, true);
    assert_eq!(hs != hs3, true);

    // Tuple & payload-enum structural equality
    let t1 = (42i64, "rust", true);
    let t2 = (42i64, "rust", true);
    let t3 = (42i64, "java", true);
    assert_eq!(t1 == t2, true);
    assert_eq!(t1 != t3, true);
    assert_eq!((1.5, 2i64) == (1.5, 2i64), true);

    let o1: Option<i64> = Some(77);
    let o2: Option<i64> = Some(77);
    let o3: Option<i64> = Some(78);
    let o4: Option<i64> = Option::default();
    assert_eq!(o1 == o2, true);
    assert_eq!(o1 == o3, false);
    assert_eq!(o1 == o4, false);
    assert_eq!(o4 == None, true);

    let pv1 = ParseValue::Labeled(Span(1, 9), 42);
    let pv2 = ParseValue::Labeled(Span(1, 9), 42);
    let pv3 = ParseValue::Labeled(Span(1, 8), 42);
    let pv4 = ParseValue::Pair(1, 9);
    assert_eq!(pv1 == pv2, true);
    assert_eq!(pv1 == pv3, false);
    assert_eq!(pv1 == pv4, false);
    assert_eq!(ParseValue::Empty == ParseValue::Empty, true);
    assert_eq!(ParseValue::Int(5) == ParseValue::Int(6), false);

    // 4. Thompson NFA regex matching on raw byte strings
    let re_api = compile_regex(br#"/api/v\d+/\w+"#);
    let re_ver = compile_regex(br#"HTTP/\d\.\d"#);
    let re_hex = compile_regex(br#"0x\w+\.?\d*"#);

    let m_api_1 = nfa_full_match(&re_api, path_str.as_bytes());
    let m_api_2 = nfa_full_match(&re_api, b"/api/v23/users_01");
    let m_api_3 = nfa_full_match(&re_api, b"/api/v/bad");
    let m_ver_1 = nfa_full_match(&re_ver, ver_str.as_bytes());
    let m_ver_2 = nfa_full_match(&re_ver, b"HTTP/10.1");
    let m_hex_1 = nfa_full_match(&re_hex, b"0xdeadbeef.42");
    let m_hex_2 = nfa_full_match(&re_hex, b"0xCAFE");

    let mut nfa_score: i64 = 0;
    if m_api_1 {
        nfa_score += 1;
    }
    if m_api_2 {
        nfa_score += 2;
    }
    if !m_api_3 {
        nfa_score += 4;
    }
    if m_ver_1 {
        nfa_score += 8;
    }
    if !m_ver_2 {
        nfa_score += 16;
    }
    if m_hex_1 {
        nfa_score += 32;
    }
    if m_hex_2 {
        nfa_score += 64;
    }

    let mut vec_sum: i64 = 0;
    for &x in nums.as_slice() {
        vec_sum += x;
    }

    println!("route={} clen={} vec_sum={} nfa={}", route_code, parsed_len.unwrap(), vec_sum, nfa_score);
}
