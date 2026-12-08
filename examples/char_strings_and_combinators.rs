// Real-Rust Showcase #30 (Milestone 28):
// - Complete `char` & `u8` classification (`is_alphabetic`, `is_alphanumeric`, `is_numeric`,
//   `is_lowercase`, `is_uppercase`, `is_whitespace`, `is_ascii_control`, `is_ascii_graphic`,
//   `is_ascii_punctuation`, `len_utf8`, `is_digit`, `to_digit`, `char::from_u32`, `char::from_digit`,
//   `char::MAX`, `char::REPLACEMENT_CHARACTER`) & `eq_ignore_ascii_case` on `char`/`u8`/`&str`/`String`
// - `String` mutation methods (`insert_str`, `insert`, `remove`, `split_off`, `retain`, `clone`, `reserve`)
// - `Vec<T>` mutation methods (`append`, `split_off`, `clone`, `retain`) on scalars AND packed structs
// - Iterator combinators: tuple-SROA `.fold()`, `.reduce()`, `.partition()`, & `.unzip()`

#[derive(Copy, Clone)]
struct Item {
    id: i64,
    weight: i64,
}

fn parse_radix(s: &str, radix: u32) -> u64 {
    s.chars().filter_map(|c| c.to_digit(radix)).fold(0u64, |acc, d| acc * (radix as u64) + (d as u64))
}

fn encode_radix(mut n: u64, radix: u32) -> String {
    if n == 0 {
        return String::from("0");
    }
    let mut digits: Vec<char> = Vec::new();
    while n > 0 {
        let d = (n % (radix as u64)) as u32;
        digits.push(char::from_digit(d, radix).unwrap_or('?'));
        n /= radix as u64;
    }
    digits.reverse();
    let mut out = String::with_capacity(digits.len());
    for &c in digits.iter() {
        out.push(c);
    }
    out
}

fn main() {
    // 1. Exhaustive 0..=255 `char` classification parity vs official rustc
    let mut c_alpha: i64 = 0;
    let mut c_num: i64 = 0;
    let mut c_alnum: i64 = 0;
    let mut c_lo: i64 = 0;
    let mut c_hi: i64 = 0;
    let mut c_ws: i64 = 0;
    let mut c_ctrl: i64 = 0;
    let mut c_graph: i64 = 0;
    let mut c_punct: i64 = 0;
    let mut c_u8_ctrl: i64 = 0;
    let mut c_u8_graph: i64 = 0;
    let mut c_u8_punct: i64 = 0;
    let mut utf8_sum: usize = 0;

    for cp in 0u32..=255u32 {
        let ch = char::from_u32(cp).unwrap();
        if ch.is_alphabetic() {
            c_alpha += 1;
        }
        if ch.is_numeric() {
            c_num += 1;
        }
        if ch.is_alphanumeric() {
            c_alnum += 1;
        }
        if ch.is_lowercase() {
            c_lo += 1;
        }
        if ch.is_uppercase() {
            c_hi += 1;
        }
        if ch.is_whitespace() {
            c_ws += 1;
        }
        if ch.is_ascii_control() {
            c_ctrl += 1;
        }
        if ch.is_ascii_graphic() {
            c_graph += 1;
        }
        if ch.is_ascii_punctuation() {
            c_punct += 1;
        }
        let b = cp as u8;
        if b.is_ascii_control() {
            c_u8_ctrl += 1;
        }
        if b.is_ascii_graphic() {
            c_u8_graph += 1;
        }
        if b.is_ascii_punctuation() {
            c_u8_punct += 1;
        }
        utf8_sum += ch.len_utf8();
    }
    println!(
        "char256: a={} n={} an={} lo={} hi={} ws={} ctrl={}/{} gr={}/{} pu={}/{} u8={}",
        c_alpha,
        c_num,
        c_alnum,
        c_lo,
        c_hi,
        c_ws,
        c_ctrl,
        c_u8_ctrl,
        c_graph,
        c_u8_graph,
        c_punct,
        c_u8_punct,
        utf8_sum
    );

    // Surrogates, out-of-range, multi-byte UTF-8, Unicode whitespace & constants
    let sur = char::from_u32(0xD800u32).is_none();
    let oob = char::from_u32(0x110000u32).is_none();
    let crab = char::from_u32(0x1F980u32).unwrap();
    let ws_uni = '\u{2003}'.is_whitespace() && '\u{3000}'.is_whitespace() && !'A'.is_whitespace();
    println!(
        "uni: sur={} oob={} crab_len={} ws={} max={} repl={}",
        sur,
        oob,
        crab.len_utf8(),
        ws_uni,
        char::MAX as u32,
        char::REPLACEMENT_CHARACTER as u32
    );

    // 2. Radix parsing/formatting & `eq_ignore_ascii_case`
    let hex_v = parse_radix("Dead_Beef_0F", 16);
    let b36_v = parse_radix("Eris28", 36);
    let b36_rt = encode_radix(b36_v, 36);
    let dig_ok = 'f'.is_digit(16) && !'g'.is_digit(16) && 'Z'.is_digit(36) && '7'.is_digit(8) && !'8'.is_digit(8);
    let to_dig_map = 'c'.to_digit(16).map(|d| d * 10).unwrap_or(0);
    let eq_c = 'Q'.eq_ignore_ascii_case(&'q') && !'Q'.eq_ignore_ascii_case(&'x');
    let eq_b = b'M'.eq_ignore_ascii_case(&b'm') && !b'M'.eq_ignore_ascii_case(&b'n');
    let s_hi = String::from("HeLLo-RuSt!");
    let eq_s = s_hi.eq_ignore_ascii_case("hello-rust!") && !"abc".eq_ignore_ascii_case("abcd");
    let from_map = char::from_u32(65u32).map(|c| c.to_ascii_lowercase()).unwrap_or('?');
    println!(
        "radix: hex={} b36={} rt={} dig={} map={} eq={}/{}/{} fm={}",
        hex_v, b36_v, b36_rt, dig_ok, to_dig_map, eq_c, eq_b, eq_s, from_map
    );

    // 3. String mutations (ASCII + multi-byte UTF-8)
    let mut s = String::from("Rust!");
    s.reserve(32);
    s.insert_str(4, " GPU");
    s.insert(0, '🦀');
    let cloned = s.clone();
    let removed = s.remove(0);
    let tail = s.split_off(4);
    let mut clean = String::from("A1-é!@#_b2 € 9");
    clean.retain(|c| c.is_alphanumeric() || c == '-');
    println!("str: cloned={} rem_len={} head={} tail={} clean={}", cloned, removed.len_utf8(), s, tail, clean);

    // 4. Vec<T> mutations on scalars and packed aggregate structs
    let mut a: Vec<Item> = Vec::new();
    a.push(Item { id: 1, weight: 5 });
    a.push(Item { id: 2, weight: 15 });
    let mut b: Vec<Item> = Vec::new();
    b.push(Item { id: 3, weight: 8 });
    b.push(Item { id: 4, weight: 20 });
    b.push(Item { id: 5, weight: 12 });
    a.append(&mut b);
    let a_clone = a.clone();
    let mut right = a.split_off(2);
    right.retain(|it| it.weight >= 10);
    println!(
        "vec: b_empty={} clone_len={} left={} right_len={} r0={}:{} r1={}:{}",
        b.is_empty(),
        a_clone.len(),
        a.len(),
        right.len(),
        right[0].id,
        right[0].weight,
        right[1].id,
        right[1].weight
    );

    // 5. Tuple-SROA `.fold()`, `.reduce()`, `.partition()`, & `.unzip()`
    let nums = [3i64, 1, 4, 1, 5, 9, 2, 6];
    let (sum, cnt, prod): (i64, usize, i64) = nums.iter().fold((0, 0, 1), |(s, c, p), &x| (s + x, c + 1, p * x));
    let (fib20, _) = (0..20).fold((0i64, 1i64), |(x, y), _| (y, x + y));
    let red_sum = nums.iter().copied().reduce(|x, y| x + y).unwrap_or(-1);
    let empty: [i64; 0] = [];
    let red_empty = empty.iter().copied().reduce(|x, y| x + y).is_none();
    let (evens, odds): (Vec<i64>, Vec<i64>) = (1i64..=10i64).partition(|&x| x % 2 == 0);
    let xs = [10i64, 20, 30, 40];
    let ys = [1i64, 2, 3, 4];
    let (uz_a, uz_b): (Vec<i64>, Vec<i64>) =
        xs.iter().copied().zip(ys.iter().copied()).map(|(u, v)| (u + v, u - v)).unzip();
    let (dz_a, dz_b): (Vec<i64>, Vec<i64>) = xs.iter().copied().zip(ys.iter().copied()).unzip();
    let (en_idx, en_val): (Vec<usize>, Vec<i64>) = ys.iter().copied().enumerate().unzip();
    let (lo_v, hi_v): (i64, i64) = nums.iter().fold((100i64, 0i64), |(lo, hi), &x| {
        let nlo = if x < lo { x } else { lo };
        let nhi = if x > hi { x } else { hi };
        (nlo, nhi)
    });
    let pair_arr = [(1i64, 10i64), (2i64, 20i64), (3i64, 30i64)];
    let pair_red: Option<(i64, i64)> = pair_arr.iter().copied().reduce(|(a, b), (c, d)| (a + c, b + d));
    let (pr0, pr1) = pair_red.unwrap();
    println!(
        "iter: sum={} cnt={} prod={} fib20={} red={}/{} part={}/{} uz={}/{} dz={}/{} en={}/{} lh={}/{} pr={}/{}",
        sum,
        cnt,
        prod,
        fib20,
        red_sum,
        red_empty,
        evens.iter().copied().sum::<i64>(),
        odds.iter().copied().sum::<i64>(),
        uz_a.iter().copied().sum::<i64>(),
        uz_b.iter().copied().sum::<i64>(),
        dz_a.iter().copied().sum::<i64>(),
        dz_b.iter().copied().sum::<i64>(),
        en_idx.iter().copied().sum::<usize>(),
        en_val.iter().copied().sum::<i64>(),
        lo_v,
        hi_v,
        pr0,
        pr1
    );
}
