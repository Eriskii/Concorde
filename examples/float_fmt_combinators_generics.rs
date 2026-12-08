use std::num::ParseFloatError;

fn id<T>(x: T) -> T {
    x
}

fn swap_pair<A, B>(p: (A, B)) -> (B, A) {
    (p.1, p.0)
}

fn first_elem<T: Copy>(xs: &[T]) -> T {
    xs[0]
}

fn wrap_some<T>(x: T) -> Option<T> {
    Some(x)
}

fn checked_half(x: i64) -> Option<i64> {
    if x % 2 == 0 { Some(x / 2) } else { None }
}

fn checked_div_f64(a: f64, b: f64) -> Result<f64, i64> {
    if b == 0.0 { Err(100) } else { Ok(a / b) }
}

fn parse_float_helper(s: &str) -> Result<f64, ParseFloatError> {
    s.parse::<f64>()
}

fn main() {
    // 1. Exact IEEE-754 Dragon4 f64 formatting (println!, format!, to_string())
    let pi = 3.141592653589793f64;
    let s2 = 2.0f64.sqrt();
    let third = 1.0f64 / 3.0;
    let seventh = 1.0f64 / 7.0;
    let p3 = 0.1f64 + 0.2;
    println!("fmt1: {} {} {} {} {} {} {} {}", 0.0f64, -0.0f64, 1.0f64, -2.0f64, 3.5f64, 1.25f64, 0.1f64, 0.29f64);
    println!("fmt2: {} {} {} {} {} {} {}", p3, pi, s2, third, seventh, 0.000125f64, 9.999999999999998f64);
    println!("fmt3: {} {} {} {} {} {}", -12345.6789f64, 1e-6f64, 1e20f64, f64::INFINITY, f64::NEG_INFINITY, f64::NAN);
    let sub_min = f64::from_bits(1u64);
    let fmax = f64::MAX;
    let fmts = format!("pi={} s2={} ts={}", pi, s2, (12.75f64).to_string());
    println!("fmt4: {} sub_len={} max_len={}", fmts, sub_min.to_string().len(), fmax.to_string().len());

    // 2. Exact BigInt str::parse::<f64>() (fast path, subnormals, extreme rounding, special values, errors)
    let p_zero = parse_float_helper("-0.0").unwrap();
    let p_pi = "3.1415926535897932384626433832795".parse::<f64>().unwrap();
    let p_p3 = "0.30000000000000004".parse::<f64>().unwrap();
    let p_sci = "+42.5e-2".parse::<f64>().unwrap();
    let p_sub0 = "1e-324".parse::<f64>().unwrap();
    let p_sub1 = "3e-324".parse::<f64>().unwrap();
    let p_sub2 = "5e-324".parse::<f64>().unwrap();
    let p_bnd1 = "2.225073858507201e-308".parse::<f64>().unwrap();
    let p_bnd2 = "2.2250738585072014e-308".parse::<f64>().unwrap();
    let p_max = "1.7976931348623157e308".parse::<f64>().unwrap();
    let p_ovf = "1e400".parse::<f64>().unwrap();
    let p_ninf = "-Infinity".parse::<f64>().unwrap();
    let p_nan = "NaN".parse::<f64>().unwrap();
    let errs = "".parse::<f64>().is_err()
        && ".".parse::<f64>().is_err()
        && "1e".parse::<f64>().is_err()
        && "12.3x".parse::<f64>().is_err()
        && "abc".parse::<f64>().is_err();
    let rt_ok = p_pi.to_bits() == pi.to_bits()
        && p_p3.to_bits() == p3.to_bits()
        && p_zero.to_bits() == (-0.0f64).to_bits()
        && p_sub0.to_bits() == 0u64
        && p_sub1.to_bits() == 1u64
        && p_sub2.to_bits() == 1u64
        && p_bnd1.to_bits() == 0x000F_FFFF_FFFF_FFFFu64
        && p_bnd2.to_bits() == 0x0010_0000_0000_0000u64
        && p_max.to_bits() == f64::MAX.to_bits()
        && p_ovf.to_bits() == f64::INFINITY.to_bits()
        && p_ninf.to_bits() == f64::NEG_INFINITY.to_bits()
        && (p_nan != p_nan);
    let csv_sum: f64 = "1.5,bad,2.25,-0.75,nope,4.5".split(',').filter_map(|s| s.parse::<f64>().ok()).sum();
    println!("parse: sci={} rt={} errs={} csv={}", p_sci, rt_ok, errs, csv_sum);

    // 3. Option<T> & Result<T, E> functional combinators
    let mut side_eff = 0i64;
    let o1: Option<i64> = Some(12);
    let o_none: Option<i64> = None;
    let c1 = o1.map(|x| x * 2).filter(|&x| x > 20).and_then(|x| checked_half(x)).unwrap_or_else(|| {
        side_eff += 1;
        -1
    });
    let c2 = o1.filter(|&x| x > 100).or_else(|| Some(55)).map_or(0, |x| x + 5);
    let c3 = o_none.unwrap_or_else(|| {
        side_eff += 10;
        77
    });
    let c4 = o_none.map_or_else(|| 400 + 2, |x| x * 10);
    let str_opt: Option<&str> = Some("eris_gpu");
    let c5 = str_opt.map(|s| s.len()).unwrap_or(0);
    let c6 = o1.or(Some(99)).unwrap();
    let c7 = o_none.or(Some(88)).unwrap();
    let c8 = o1.and(Some(33)).unwrap();
    let r_from_opt: Result<i64, i64> = o_none.ok_or_else(|| 505);
    let r_from_ok = o1.ok_or(505i64).map(|x| x + 1).unwrap();
    let r1 = "21.5"
        .parse::<f64>()
        .map_err(|_| 1i64)
        .map(|x| x * 2.0)
        .and_then(|x| checked_div_f64(x, 2.0))
        .unwrap_or_else(|_| -1.0);
    let r2 = checked_div_f64(10.0, 0.0).map(|x| x + 1.0).map_err(|e| e + 7).map_or_else(|e| (e as f64) * 0.5, |v| v);
    let r3 = checked_div_f64(10.0, 0.0).or_else(|e| Result::<f64, i64>::Ok((e as f64) + 1.25)).unwrap();
    println!(
        "comb: c1={} c2={} c3={} c4={} c5={} c6={} c7={} c8={} se={} ro={} rok={} r1={} r2={} r3={}",
        c1,
        c2,
        c3,
        c4,
        c5,
        c6,
        c7,
        c8,
        side_eff,
        r_from_opt.unwrap_err(),
        r_from_ok,
        r1,
        r2,
        r3
    );

    // 4. Turbofish-free generic free-function type inference
    let gi = id(42i64);
    let gf = id(3.5);
    let gs = id("hello");
    let gb = id(true);
    let sp = swap_pair((10i64, 2.5));
    let arr_i: [i64; 3] = [100, 200, 300];
    let arr_f: [f64; 2] = [7.25, 9.5];
    let fi = first_elem(&arr_i);
    let ff = first_elem(&arr_f);
    let nested = id(swap_pair((1i64, "ok")).0);
    let chained = wrap_some(15i64).map(|x| x * 3).unwrap_or(0);
    println!(
        "gen: gi={} gf={} gs={} gb={} sp=({},{}) first=({},{}) nested={} chained={}",
        gi, gf, gs, gb, sp.0, sp.1, fi, ff, nested, chained
    );
}
