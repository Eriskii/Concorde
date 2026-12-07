//! Milestone 9 real-world Rust gauntlet:
//! - Labeled loops (`'outer: for`, `'search: while`, `'scan: loop`) with labeled
//!   `break 'lbl [val]` and `continue 'lbl` (including inside `match` arms)
//! - Struct, tuple-struct, and tuple destructuring in both `let` and `match`
//!   (with literals, ranges, OR-patterns, unit enums, `..`, guards, and `mut` bindings)
//! - Top-level `const` & `static` fixed-size arrays (`[u32; N]`, `[u8; N]`, `[i64; N]`,
//!   repeat syntax `[val; N]`, const expressions) and `const`/`static` `&str` in `.rodata`
//! - Stdlib `String` (`new`, `with_capacity`, `from`, `push`, `push_str`, `len`, `is_empty`,
//!   `as_str`, `as_bytes`, `clear`, `println!("{}")`) and `Vec<T>` indexing (`v[i]`, `v[i] = x`,
//!   `v[i] += y`) + `for` loops (`&v`, `&mut v`, `v`)

const SCALE: i64 = 3;
const CRC_NIBBLE: [u32; 16] = [
    0x0000_0000,
    0x1db7_1064,
    0x3b6e_20c8,
    0x26d9_30ac,
    0x76dc_4190,
    0x6b6b_51f4,
    0x4db2_6158,
    0x5005_713c,
    0xedb8_8320,
    0xf00f_9344,
    0xd6d6_a3e8,
    0xcb61_b38c,
    0x9b64_c2b0,
    0x86d3_d2d4,
    0xa00a_e278,
    0xbdbd_f21c,
];
static HEX_DIGITS: [u8; 16] =
    [b'0', b'1', b'2', b'3', b'4', b'5', b'6', b'7', b'8', b'9', b'a', b'b', b'c', b'd', b'e', b'f'];
const WEIGHTS: [i64; 8] = [7; 8];
const SCALED: [i64; 4] = [SCALE, SCALE * 2, -SCALE, 10 + SCALE];
const BANNER: &str = "eris-m9";
static TAG: &'static str = "ok";

#[derive(Copy, Clone)]
enum Zone {
    Origin,
    Axis,
    Quad,
}

#[derive(Copy, Clone)]
struct Point {
    x: i64,
    y: i64,
    zone: Zone,
}

#[derive(Copy, Clone)]
struct Color(u32, u32, u32);

impl Point {
    fn score(&self) -> i64 {
        let Point { x, y: mut py, .. } = *self;
        py += x * 2;
        py
    }
}

fn classify_pair(a: i64, b: i64) -> i64 {
    match (a, b) {
        (0, 0) | (1, 1) => 100,
        (0, y) => 200 + y,
        (1..=5, y) if y > 0 => 300 + y * 10,
        (x, 0) => 400 + x,
        (x, y) => x * 7 + y,
    }
}

fn classify_point(p: Point) -> i64 {
    match p {
        Point { x: 0, y: 0, zone: Zone::Origin } => 1,
        Point { x: 0, y, .. } => 10 + y,
        Point { x: 1..=10, y: 0, zone: Zone::Axis } => 20 + p.x,
        Point { x, y, zone: Zone::Quad } if x == y => 30 + x,
        Point { x, y, .. } => x + y,
    }
}

fn classify_color(c: Color) -> u32 {
    match c {
        Color(255, g, b) => 1000 + g + b,
        Color(r, 0, b) if r > 100 => 2000 + r + b,
        Color(r, g, b) => r * 3 + g * 2 + b,
    }
}

fn sum_u32_slice(s: &[u32]) -> u32 {
    let mut acc: u32 = 0;
    for &x in s {
        acc = acc.wrapping_add(x);
    }
    acc
}

fn labeled_matrix_search(target: i64) -> i64 {
    let mut row: i64 = 0;
    let found = 'outer: loop {
        let mut col: i64 = 0;
        'inner: while col < 8 {
            col += 1;
            if col == 3 {
                continue 'inner;
            }
            let val = row * 10 + col;
            match val {
                25 => break 'outer val * 100 + row,
                v if v == target => break 'outer v,
                _ => {}
            }
        }
        row += 1;
        if row >= 6 {
            break 'outer -1;
        }
    };

    let mut skips: i64 = 0;
    'rows: for r in 0..5 {
        for c in 0..5 {
            if c == 2 {
                skips += 1;
                continue 'rows;
            }
            skips += r + c;
        }
    }
    found + skips
}

fn labeled_return_loop(limit: i64) -> i64 {
    let mut i: i64 = 0;
    return 'find: loop {
        i += 1;
        if i * i > limit {
            break 'find i;
        }
    };
}

fn crc32_nibble_hash(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xffff_ffff;
    for &b in data {
        let lo = (crc ^ (b as u32)) & 0x0f;
        crc = (crc >> 4) ^ CRC_NIBBLE[lo as usize];
        let hi = (crc ^ ((b as u32) >> 4)) & 0x0f;
        crc = (crc >> 4) ^ CRC_NIBBLE[hi as usize];
    }
    !crc
}

fn main() {
    // 1. Labeled loops
    let m1 = labeled_matrix_search(44);
    let m2 = labeled_matrix_search(99);
    let r1 = labeled_return_loop(50);
    println!("loops {} {} {}", m1, m2, r1);

    // 2. Struct, tuple-struct & tuple destructuring in `let` and `match`
    let p0 = Point { x: 0, y: 0, zone: Zone::Origin };
    let p1 = Point { x: 0, y: 9, zone: Zone::Axis };
    let p2 = Point { x: 4, y: 0, zone: Zone::Axis };
    let p3 = Point { x: 5, y: 5, zone: Zone::Quad };
    let p4 = Point { x: 7, y: 2, zone: Zone::Quad };
    let Point { x: px, y: mut py, .. } = p4;
    py += px;
    let c0 = Color(255, 10, 20);
    let c1 = Color(150, 0, 5);
    let c2 = Color(12, 34, 56);
    let Color(cr, mut cg, _) = c2;
    cg += cr;
    println!(
        "pats {} {} {} {} {} {} {} {} {} {} {} {}",
        classify_pair(0, 0),
        classify_pair(0, 8),
        classify_pair(3, 4),
        classify_pair(9, 0),
        classify_pair(6, 2),
        classify_point(p0) + classify_point(p1) + classify_point(p2) + classify_point(p3) + classify_point(p4),
        p4.score(),
        py,
        classify_color(c0),
        classify_color(c1),
        classify_color(c2),
        cg
    );

    // 3. Top-level const/static arrays & &str
    let mut w_sum: i64 = 0;
    for &w in &WEIGHTS {
        w_sum += w;
    }
    let mut s_sum: i64 = 0;
    for &x in &SCALED {
        s_sum += x;
    }
    let slice_crc = sum_u32_slice(&CRC_NIBBLE[2..6]);
    let full_crc = sum_u32_slice(&CRC_NIBBLE);
    let mut hex_xor: u32 = 0;
    for &d in &HEX_DIGITS {
        hex_xor ^= d as u32;
    }
    let msg_crc = crc32_nibble_hash(BANNER.as_bytes());
    println!(
        "consts {} {} {} {} {} {} {} {} {}",
        BANNER,
        TAG,
        CRC_NIBBLE.len(),
        w_sum,
        s_sum,
        slice_crc,
        full_crc,
        hex_xor,
        msg_crc
    );

    // 4. String & Vec<T> ergonomics
    let mut s = String::from(BANNER);
    s.push(':');
    s.push_str(TAG);
    s.push('!');
    let len1 = s.len();
    let crc_s = crc32_nibble_hash(s.as_bytes());
    println!("str1 {} {} {} {}", s, &s, len1, crc_s);
    s.clear();
    let was_empty = if s.is_empty() { 1 } else { 0 };
    let mut hex_str = String::with_capacity(8);
    let mut shift: i64 = 28;
    while shift >= 0 {
        let nib = ((msg_crc >> (shift as u32)) & 0x0f) as usize;
        hex_str.push(HEX_DIGITS[nib] as char);
        shift -= 4;
    }
    println!("str2 {} {} {}", was_empty, hex_str.as_str(), hex_str.len());

    let mut v: Vec<i64> = Vec::with_capacity(8);
    for i in 0..6 {
        v.push((i + 1) * 10);
    }
    v[2] = 99;
    v[4] += 7;
    let mut sum_ref: i64 = 0;
    for &x in &v {
        sum_ref += x;
    }
    for p in &mut v {
        *p = *p * 2 + 1;
    }
    let mut sum_owned: i64 = 0;
    let v_len = v.len();
    for x in v {
        sum_owned += x;
    }
    println!("vec {} {} {}", v_len, sum_ref, sum_owned);
}
