// Real Rust Showcase #20 (Milestone 17):
// Generic Trait Impls (`impl<T> Trait for Struct<T>`), Trait-Bounded Generics (`fn f<T: Trait>`),
// Default Trait Methods Calling Sibling Methods, Native 1-Insn ARM64 `f64::floor`/`ceil`/`round`/`trunc`,
// `i64/u32/u8::pow`, `std::cmp::{min, max}`, `&str::find`/`rfind`/`strip_prefix`/`strip_suffix`
// (both `&str` and UTF-8 `char` patterns!), and `Vec::extend_from_slice`!

use std::cmp::{max, min};

trait ToF64 {
    fn to_f64(&self) -> f64;
}

impl ToF64 for i64 {
    fn to_f64(&self) -> f64 {
        *self as f64
    }
}

impl ToF64 for f64 {
    fn to_f64(&self) -> f64 {
        *self
    }
}

trait Metric {
    fn raw_score(&self) -> f64;
    fn scaled_score(&self) -> f64 {
        self.raw_score() * 10.0
    }
    fn rounded_score(&self) -> i64 {
        self.scaled_score().round() as i64
    }
}

struct Pair<T> {
    a: T,
    b: T,
}

impl<T> Pair<T> {
    fn new(a: T, b: T) -> Self {
        Self { a, b }
    }
}

impl<T: ToF64> Metric for Pair<T> {
    fn raw_score(&self) -> f64 {
        self.a.to_f64() + self.b.to_f64()
    }
}

fn sum_metrics<M: Metric>(x: &M, y: &M) -> i64 {
    x.rounded_score() + y.rounded_score()
}

fn best_metric<M>(x: &M, y: &M) -> i64
where
    M: Metric,
{
    max(x.rounded_score(), y.rounded_score())
}

fn parse_route_port(url: &str) -> i64 {
    let rest = if let Some(s) = url.strip_prefix("https://") {
        s
    } else if let Some(s) = url.strip_prefix("http://") {
        s
    } else {
        return -1;
    };
    let clean = match rest.strip_suffix(".html") {
        Some(s) => s,
        None => rest,
    };
    let slash = clean.find('/').unwrap_or(clean.len());
    let host_port = &clean[0..slash];
    let colon = match host_port.rfind(':') {
        Some(idx) => idx,
        None => return 80,
    };
    let port_str = &host_port[colon + 1..host_port.len()];
    let mut port = 0i64;
    for &b in port_str.as_bytes() {
        if b.is_ascii_digit() {
            port = port * 10 + ((b - b'0') as i64);
        }
    }
    port
}

fn main() {
    // 1. Generic Trait Impls (`impl<T> Metric for Pair<T>`) + Trait Bounds + Default Methods
    let pi: Pair<i64> = Pair::<i64>::new(3, 4);
    let pj: Pair<i64> = Pair::<i64>::new(5, 6);
    let pf: Pair<f64> = Pair::<f64>::new(1.25, 2.5);
    let pg: Pair<f64> = Pair::<f64>::new(0.15, 0.25);
    println!(
        "traits sum_i={} best_i={} sum_f={} best_f={}",
        sum_metrics::<Pair<i64>>(&pi, &pj),
        best_metric::<Pair<i64>>(&pi, &pj),
        sum_metrics::<Pair<f64>>(&pf, &pg),
        best_metric::<Pair<f64>>(&pf, &pg)
    );

    // 2. Native 1-insn ARM64 IEEE-754 rounding (`FRINTM`, `FRINTP`, `FRINTA`, `FRINTZ`)
    let samples = [2.3f64, 2.5, 2.7, -2.3, -2.5, -2.7, 3.5, -3.5, 0.0, -0.0];
    let mut rhash = 0i64;
    let mut i = 0usize;
    while i < 10 {
        let x = samples[i];
        let fl = x.floor() as i64;
        let ce = x.ceil() as i64;
        let ro = x.round() as i64;
        let tr = x.trunc() as i64;
        rhash = rhash * 31 + fl * 1000 + ce * 100 + ro * 10 + tr;
        i += 1;
    }
    // Check negative zero sign preservation on `-0.0f64.floor()` / `.trunc()`!
    let nz_bits = (-0.0f64).floor().to_bits();
    let pz_bits = (0.0f64).ceil().to_bits();
    assert_eq!(nz_bits, (-0.0f64).to_bits());
    assert_eq!(pz_bits, (0.0f64).to_bits());
    println!("rounding hash={} ties={} {}", rhash, (2.5f64).round() as i64, (-2.5f64).round() as i64);

    // 3. `pow` across signed/unsigned integer widths + `std::cmp::{min, max}`
    let p1 = 2i64.pow(10);
    let p2 = (-3i64).pow(3);
    let p3 = (-3i64).pow(4);
    let p4 = 0i64.pow(0);
    let p5 = 3u32.pow(5) as i64;
    let p6 = 2u8.pow(7) as i64;
    let cm = min(p1, p3) + max(p2, p5) + std::cmp::min(100i64, p6) + std::cmp::max(-50i64, p2);
    println!("pow={} {} {} {} {} {} cmp={}", p1, p2, p3, p4, p5, p6, cm);

    // 4. `&str::find`, `rfind`, `strip_prefix`, `strip_suffix` (with `&str` AND UTF-8 `char`!)
    let u1 = parse_route_port("https://api.eris.local:8443/v1/index.html");
    let u2 = parse_route_port("http://localhost:3000/health");
    let u3 = parse_route_port("https://example.org/docs");
    let u4 = parse_route_port("ftp://invalid");
    let s = "ababa";
    let f_aba = s.find("aba").unwrap();
    let rf_aba = s.rfind("aba").unwrap();
    let f_empty = s.find("").unwrap();
    let rf_empty = s.rfind("").unwrap();
    let f_none = s.find("xyz") == None;
    let euro = "price:€42/€99";
    let f_euro = euro.find('€').unwrap();
    let rf_euro = euro.rfind('€').unwrap();
    let sp_ok = euro.strip_prefix("price:").unwrap();
    let ss_ok = sp_ok.strip_suffix("/€99").unwrap();
    let ss_none = euro.strip_suffix("nope") == None;
    println!(
        "str ports={} {} {} {} find={} {} {} {} {} euro={} {} strip={} {}",
        u1, u2, u3, u4, f_aba, rf_aba, f_empty, rf_empty, f_none as i64, f_euro, rf_euro, ss_ok, ss_none as i64
    );

    // 5. `Vec::extend_from_slice` on `Vec<i64>` and `Vec<u8>` + `String::push_str`
    let mut vi: Vec<i64> = vec![10, 20];
    let arr = [30i64, 40, 50];
    vi.extend_from_slice(&arr);
    let vi2: Vec<i64> = vec![60, 70];
    vi.extend_from_slice(vi2.as_slice());
    let mut sum_v = 0i64;
    let mut k = 0usize;
    while k < vi.len() {
        sum_v += vi[k];
        k += 1;
    }

    let mut vb: Vec<u8> = Vec::new();
    vb.extend_from_slice(b"ERIS");
    vb.extend_from_slice(b"-GPU");
    let mut sum_b = 0i64;
    k = 0;
    while k < vb.len() {
        sum_b += vb[k] as i64;
        k += 1;
    }

    let mut msg = String::from("ok:");
    msg.push_str(ss_ok);
    println!("vec_ext len={} sum={} vb_len={} vb_sum={} msg={}", vi.len(), sum_v, vb.len(), sum_b, msg);
}
