// Real-world Rust gauntlet 13:
// Exercises Milestone 7 features:
//   - Tuple structs (concrete, nested, generic) & unit structs + `.0`/`.1` read/write/`&mut`
//   - Explicit enum discriminants (negative, auto-increment, >= 32), enum-to-int `as` casts,
//     and exhaustive `match` without wildcard
//   - `match` OR-patterns (`|`), range patterns (`..=`, `..`, const ranges), and guards (`if cond`)
//   - `for` iteration over `[T; N]`, `&[T; N]`, `&mut [T; N]`, `&[T]`, `&mut [T]`, `s.as_bytes()`
//   - `loop` returning values (`let x = loop { ... break val; };`, tail `loop`, `match => break val`)

const LOW_BAND: i64 = 1;
const HIGH_BAND: i64 = 25;

#[derive(Copy, Clone)]
enum HttpStatus {
    Ok = 200,
    Created = 201,
    NoContent = 204,
    BadRequest = 400,
    NotFound = 404,
    ServerError = 500,
}

#[derive(Copy, Clone)]
enum Priority {
    Low = -1,
    Normal,
    Elevated = 10,
    Critical,
}

#[derive(Copy, Clone)]
struct Meters(f64);

impl Meters {
    fn new(v: f64) -> Self {
        Self(v)
    }

    fn scale(&mut self, k: f64) {
        self.0 = self.0 * k;
    }

    fn value(&self) -> f64 {
        self.0
    }
}

#[derive(Copy, Clone)]
struct Segment(Meters, Meters);

#[derive(Copy, Clone)]
struct Color(u8, u8, u8);

struct Marker;

impl Marker {
    fn tag(&self) -> i64 {
        777
    }
}

#[derive(Copy, Clone)]
struct Pair<T>(T, T);

impl<T: Copy> Pair<T> {
    fn new(a: T, b: T) -> Self {
        Self(a, b)
    }

    fn first(&self) -> T {
        self.0
    }

    fn second(&self) -> T {
        self.1
    }

    fn swap(&mut self) {
        let tmp = self.0;
        self.0 = self.1;
        self.1 = tmp;
    }
}

fn status_category(s: HttpStatus, strict: bool) -> i64 {
    match s {
        HttpStatus::Ok | HttpStatus::Created if strict => 20,
        HttpStatus::Ok | HttpStatus::Created | HttpStatus::NoContent => 2,
        HttpStatus::BadRequest | HttpStatus::NotFound => 4,
        HttpStatus::ServerError => 5,
    }
}

fn classify_band(n: i64) -> i64 {
    match n {
        -100..-10 => -2,
        -10..0 => -1,
        0 => 0,
        LOW_BAND..=HIGH_BAND if n % 5 == 0 => 50,
        LOW_BAND..=HIGH_BAND => 10,
        x if x > 100 => {
            let bonus = x - 100;
            1000 + bonus
        }
        x if x % 2 == 0 => x / 2,
        x => x * 3 + 1,
    }
}

fn score_option(opt: Option<i64>) -> i64 {
    match opt {
        Some(v) if v > 100 => v * 3,
        Some(v) if v > 0 => v * 2,
        Some(v) => -v,
        None => -999,
    }
}

fn count_char_classes(text: &str) -> (i64, i64, i64, i64) {
    let mut letters: i64 = 0;
    let mut digits: i64 = 0;
    let mut spaces: i64 = 0;
    let mut other: i64 = 0;
    for &b in text.as_bytes() {
        match b {
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => letters += 1,
            b'0'..=b'9' => digits += 1,
            b' ' | b'\t' | b'\n' => spaces += 1,
            _ => other += 1,
        }
    }
    (letters, digits, spaces, other)
}

fn sum_slice(xs: &[i64]) -> i64 {
    let mut acc: i64 = 0;
    for &x in xs {
        if x < 0 {
            continue;
        }
        acc += x;
    }
    acc
}

fn double_in_place(xs: &mut [i64]) {
    for p in xs {
        *p = *p * 2 + 1;
    }
}

fn find_first_divisible(xs: &[i64], divisor: i64) -> i64 {
    let mut i: i64 = 0;
    let n = xs.len() as i64;
    loop {
        if i >= n {
            break -1;
        }
        let v = xs[i as usize];
        match v % divisor {
            0 => break v,
            _ => i += 1,
        }
    }
}

fn main() {
    // 1. Explicit enum discriminants + casts + exhaustive match with OR & guards
    let codes = [
        HttpStatus::Ok,
        HttpStatus::Created,
        HttpStatus::NoContent,
        HttpStatus::BadRequest,
        HttpStatus::NotFound,
        HttpStatus::ServerError,
    ];
    let mut code_sum: i64 = 0;
    let mut cat_strict: i64 = 0;
    let mut cat_loose: i64 = 0;
    for s in codes {
        code_sum += s as i64;
        cat_strict = cat_strict * 100 + status_category(s, true);
        cat_loose = cat_loose * 10 + status_category(s, false);
    }
    let nf_u8 = HttpStatus::NotFound as u8;
    let prio_sum =
        (Priority::Low as i64) + (Priority::Normal as i64) + (Priority::Elevated as i64) + (Priority::Critical as i64);
    println!("enums: {} {} {} {} {}", code_sum, nf_u8, prio_sum, cat_strict, cat_loose);

    // 2. Match ranges, OR-patterns, const ranges, and guards
    let samples = [-50, -10, -1, 0, 5, 13, 25, 40, 41, 107];
    let mut band_hash: i64 = 0;
    for &n in &samples {
        band_hash = band_hash * 31 + classify_band(n);
    }
    let opt_sum = score_option(Some(150)) + score_option(Some(12)) + score_option(Some(-7)) + score_option(None);
    let counts = count_char_classes("Eris_GPU_v7: 2026!\tOK\n");
    println!("match: {} {} {} {} {} {}", band_hash, opt_sum, counts.0, counts.1, counts.2, counts.3);

    // 3. Tuple structs, nested tuple structs, generic tuple structs, unit structs
    let mut m = Meters::new(12.5);
    m.scale(2.0);
    let seg = Segment(m, Meters(7.5));
    let seg_len = (seg.0.value() + seg.1.0) as i64;

    let mut c = Color(10u8, 20u8, 30u8);
    c.1 += 15u8;
    let c2_ref = &mut c.2;
    *c2_ref = 200u8;
    let color_sum = (c.0 as i64) + (c.1 as i64) + (c.2 as i64);

    let mut pi = Pair::<i64>::new(11, 22);
    pi.swap();
    let mut pf = Pair::<f64>::new(1.5, 4.5);
    pf.0 = pf.0 + pf.1;
    let mk = Marker;
    println!(
        "tstructs: {} {} {} {} {} {}",
        seg_len,
        color_sum,
        pi.first(),
        pi.second(),
        (pf.first() * 10.0) as i64,
        mk.tag()
    );

    // 4. Collection `for` loops (by-value, `&arr`, `&mut arr`, slices, `&mut [u8]`)
    let mut nums = [3, -2, 5, 8, -1, 12];
    let before_sum = sum_slice(&nums);
    double_in_place(&mut nums);
    let mut ref_sum: i64 = 0;
    for p in &nums {
        ref_sum += *p;
    }
    let mut bytes = [0x12u8, 0x34u8, 0x56u8, 0x78u8];
    for b in &mut bytes {
        *b = *b ^ 0x5Au8;
    }
    let mut bxor: i64 = 0;
    for b in bytes {
        bxor = (bxor << 8) | (b as i64);
    }
    println!("iters: {} {} {}", before_sum, ref_sum, bxor);

    // 5. `loop` returning values (`let x = loop`, tail `loop`, `match => break val`)
    let mut acc: i64 = 1;
    let power_over_1000 = loop {
        if acc > 1000 {
            break acc;
        }
        acc *= 3;
    };
    let found_div7 = find_first_divisible(&nums, 7);
    let found_div99 = find_first_divisible(&nums, 99);
    println!("loops: {} {} {}", power_over_1000, found_div7, found_div99);
}
