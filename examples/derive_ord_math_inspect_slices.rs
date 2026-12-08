//! Milestone 42 Showcase #37:
//! - `#[derive(PartialOrd, Ord)]` (named structs, tuple structs, unit structs, explicit-discriminant
//!   and payload enums, `f64` NaN `PartialOrd`), `Vec::sort()` on derived `Ord` types, `.lt/.le/.gt/.ge`
//! - Pure-Rust IEEE-754 transcendental `f64` math (`sin`, `cos`, `tan`, `exp`, `exp2`, `ln`,
//!   `log2`, `log10`, `powf`, `atan`, `atan2`, `asin`, `acos`, `hypot`, `cbrt`, `sinh`, `cosh`, `tanh`)
//! - `Option::inspect`, `Result::{inspect, inspect_err}`, `Option::xor`, `Result::{copied, cloned}`,
//!   `std::cmp::{min_by, max_by, min_by_key, max_by_key}`
//! - `slice::{get, get_mut, split_at_checked, is_sorted_by, is_sorted_by_key}`, `Vec::pop_if`
//! - `Iterator::map_while`, `std::iter::repeat_n`, `HashMap`/`BTreeMap::{into_keys, into_values}`, `.cycle()`

use std::cmp::{Ordering, max_by, max_by_key, min_by, min_by_key};
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::{E, FRAC_PI_2, FRAC_PI_4, PI};
use std::iter::repeat_n;

#[derive(PartialEq, Eq, PartialOrd, Ord, Clone)]
struct Task {
    priority: i64,
    id: i64,
    tag: String,
}

#[derive(PartialEq, Eq, PartialOrd, Ord, Copy, Clone)]
struct Version(i64, i64, i64);

#[derive(PartialEq, Eq, PartialOrd, Ord, Copy, Clone)]
struct Marker;

#[derive(PartialEq, Eq, PartialOrd, Ord, Copy, Clone)]
enum Level {
    High = 10,
    Low = 2,
    Mid = 5,
}

#[derive(PartialEq, Eq, PartialOrd, Ord, Clone)]
enum Event {
    Ping,
    Delay(i64),
    Alert(i64, i64),
}

#[derive(PartialEq, PartialOrd, Clone)]
struct Score {
    tier: i64,
    val: f64,
}

fn ord_tag(o: Ordering) -> i64 {
    match o {
        Ordering::Less => -1,
        Ordering::Equal => 0,
        Ordering::Greater => 1,
    }
}

fn opt_ord_tag(o: Option<Ordering>) -> i64 {
    match o {
        Some(x) => ord_tag(x),
        None => 99,
    }
}

fn demo_derive_ord() {
    let mut tasks: Vec<Task> = vec![
        Task { priority: 2, id: 5, tag: String::from("beta") },
        Task { priority: 1, id: 9, tag: String::from("zeta") },
        Task { priority: 2, id: 5, tag: String::from("alpha") },
        Task { priority: 1, id: 3, tag: String::from("gamma") },
    ];
    tasks.sort();
    for t in tasks.iter() {
        println!("task:{}:{}:{}", t.priority, t.id, t.tag);
    }

    let t0 = &tasks[0];
    let t1 = &tasks[1];
    println!(
        "rel:{}:{}:{}:{}:{}",
        t0.lt(t1),
        t0.le(t0),
        t1.gt(t0),
        t1.ge(t1),
        ord_tag(t0.cmp(t1).then_with(|| Ordering::Greater))
    );

    let mut vers: Vec<Version> = vec![Version(2, 1, 0), Version(1, 9, 4), Version(2, 0, 9), Version(1, 9, 2)];
    vers.sort();
    for v in vers.iter() {
        println!("ver:{}.{}.{}", v.0, v.1, v.2);
    }

    let m1 = Marker;
    let m2 = Marker;
    println!("marker:{}:{}", ord_tag(m1.cmp(&m2)), opt_ord_tag(m1.partial_cmp(&m2)));

    // Explicit non-monotonic discriminants: Low(2) < Mid(5) < High(10)
    let mut lvls: Vec<Level> = vec![Level::High, Level::Low, Level::Mid, Level::Low];
    lvls.sort();
    for l in lvls.iter() {
        let code = match l {
            Level::Low => 2,
            Level::Mid => 5,
            Level::High => 10,
        };
        println!("lvl:{}", code);
    }

    let mut evs: Vec<Event> = vec![
        Event::Alert(3, 1),
        Event::Delay(50),
        Event::Ping,
        Event::Alert(2, 9),
        Event::Alert(2, 4),
        Event::Delay(10),
    ];
    evs.sort();
    for e in evs.iter() {
        match e {
            Event::Ping => println!("ev:ping"),
            Event::Delay(d) => println!("ev:delay:{}", d),
            Event::Alert(sev, code) => println!("ev:alert:{}:{}", sev, code),
        }
    }

    let s1 = Score { tier: 1, val: 2.5 };
    let s2 = Score { tier: 1, val: 4.0 };
    let sn = Score { tier: 1, val: f64::NAN };
    let s3 = Score { tier: 2, val: f64::NAN };
    println!(
        "score:{}:{}:{}:{}",
        opt_ord_tag(s1.partial_cmp(&s2)),
        opt_ord_tag(s2.partial_cmp(&s1)),
        opt_ord_tag(s1.partial_cmp(&sn)),
        opt_ord_tag(s1.partial_cmp(&s3))
    );
}

fn q12(x: f64) -> i64 {
    (x * 1_000_000_000_000.0).round() as i64
}

fn demo_transcendental_math() {
    let a = 0.7_f64;
    let b = -1.3_f64;
    let big = 100.0_f64;
    println!(
        "trig:{}:{}:{}:{}:{}:{}",
        q12(a.sin()),
        q12(a.cos()),
        q12(a.tan()),
        q12(b.sin()),
        q12(big.sin()),
        q12(FRAC_PI_4.tan())
    );
    println!(
        "exp:{}:{}:{}:{}:{}:{}",
        q12(1.5_f64.exp()),
        q12((-2.25_f64).exp()),
        q12(3.5_f64.exp2()),
        E.ln(),
        8.0_f64.log2(),
        1000.0_f64.log10()
    );
    println!(
        "pow:{}:{}:{}:{}:{}",
        q12(2.5_f64.powf(3.2)),
        (-2.0_f64).powf(3.0),
        0.0_f64.powf(0.0),
        (-27.0_f64).cbrt(),
        3.0_f64.hypot(4.0)
    );
    println!(
        "inv:{}:{}:{}:{}:{}",
        q12(1.0_f64.atan()),
        q12((-1.0_f64).atan2(-1.0)),
        q12(0.5_f64.asin()),
        q12(0.5_f64.acos()),
        FRAC_PI_2.cos().abs() < 1e-15
    );
    println!(
        "hyp:{}:{}:{}:{}:{}:{}:{}",
        q12(1.2_f64.sinh()),
        q12(1.2_f64.cosh()),
        q12(1.2_f64.tanh()),
        f64::INFINITY.tanh(),
        (-f64::INFINITY).exp(),
        0.0_f64.ln().is_infinite(),
        (-1.0_f64).ln().is_nan()
    );
    println!("pi_sin:{}", q12((PI / 6.0).sin()));
}

fn demo_combinators_and_cmp() {
    let mut log_sum: i64 = 0;
    let mut err_sum: i64 = 0;
    let o1: Option<i64> = Some(14);
    let o2: Option<i64> = None;
    let v1 = o1
        .inspect(|x| {
            log_sum += *x;
        })
        .map(|x| x * 2)
        .unwrap_or(0);
    let v2 = o2
        .inspect(|x| {
            log_sum += *x;
        })
        .unwrap_or(-1);

    let r1: Result<i64, i64> = Ok(21);
    let r2: Result<i64, i64> = Err(99);
    let rv1 = r1
        .inspect(|x| {
            log_sum += *x;
        })
        .inspect_err(|e| {
            err_sum += *e;
        })
        .unwrap_or(0);
    let rv2 = r2
        .inspect(|x| {
            log_sum += *x;
        })
        .inspect_err(|e| {
            err_sum += *e;
        })
        .unwrap_or(-2);
    println!("insp:{}:{}:{}:{}:{}:{}", v1, v2, rv1, rv2, log_sum, err_sum);

    let x_ss: Option<i64> = Some(1).xor(Some(2));
    let x_sn: Option<i64> = Some(3).xor(None);
    let x_ns: Option<i64> = None.xor(Some(4));
    let x_nn: Option<i64> = None.xor(None);
    println!("xor:{}:{}:{}:{}", x_ss.unwrap_or(-1), x_sn.unwrap_or(-1), x_ns.unwrap_or(-1), x_nn.unwrap_or(-1));

    let raw_n: i64 = 77;
    let res_ref: Result<&i64, i64> = Ok(&raw_n);
    let res_val: Result<i64, i64> = res_ref.copied();
    let owned_s = String::from("hello");
    let res_sref: Result<&String, i64> = Ok(&owned_s);
    let res_sval: Result<String, i64> = res_sref.cloned();
    let res_own: Result<i64, i64> = Ok(55);
    let res_c2 = res_own.as_ref().copied().unwrap_or(0);
    let opt_sref: Option<&String> = Some(&owned_s);
    let opt_sval: Option<String> = opt_sref.cloned();
    println!("rcopy:{}:{}:{}:{}", res_val.unwrap_or(0), res_sval.unwrap(), res_c2, opt_sval.unwrap());

    // Tie-break check: min_by* returns first on equal, max_by* returns second on equal
    let p1 = (10i64, 1i64);
    let p2 = (10i64, 2i64);
    let p3 = (7i64, 3i64);
    let mn_tie = min_by(p1, p2, |a, b| a.0.cmp(&b.0));
    let mx_tie = max_by(p1, p2, |a, b| a.0.cmp(&b.0));
    let mn_k = min_by_key(p1, p3, |x| x.0);
    let mx_k = max_by_key(p1, p2, |x| x.0);
    println!("cmpfn:{}:{}:{}:{}", mn_tie.1, mx_tie.1, mn_k.0, mx_k.1);
}

fn demo_slices_and_pop_if() {
    let mut arr = [10i64, 20, 30, 40, 50];
    let g_ok = arr.get(2).copied().unwrap_or(-1);
    let g_oob = arr.get(9).copied().unwrap_or(-1);
    let sub1 = arr.get(1..4).map(|s| s.len() as i64).unwrap_or(-1);
    let sub2 = arr.get(1..=3).map(|s| s[2]).unwrap_or(-1);
    let sub3 = arr.get(..2).map(|s| s[0] + s[1]).unwrap_or(-1);
    let sub4 = arr.get(3..).map(|s| s[0] + s[1]).unwrap_or(-1);
    let sub_rev = arr.get(3..1).is_none();
    let sub_oob = arr.get(0..99).is_none();
    println!("sget:{}:{}:{}:{}:{}:{}:{}:{}", g_ok, g_oob, sub1, sub2, sub3, sub4, sub_rev, sub_oob);

    if let Some(slot) = arr.get_mut(1) {
        *slot += 7;
    }
    let gm_oob = arr.get_mut(99).is_none();
    println!("sgmut:{}:{}", arr[1], gm_oob);

    let (l_sum, r_sum) = match arr.split_at_checked(2) {
        Some((l, r)) => (l.iter().copied().sum::<i64>(), r.iter().copied().sum::<i64>()),
        None => (-1, -1),
    };
    let sac_oob = arr.split_at_checked(6).is_none();
    println!("sac:{}:{}:{}", l_sum, r_sum, sac_oob);

    let desc = [9i64, 7, 7, 2, 1];
    let not_desc = [9i64, 5, 6, 1];
    let by_mod = [21i64, 12, 35, 9];
    let empty_s: [i64; 0] = [];
    println!(
        "sorted:{}:{}:{}:{}:{}",
        desc.is_sorted_by(|a, b| a >= b),
        not_desc.is_sorted_by(|a, b| a >= b),
        by_mod.is_sorted_by_key(|x| x % 10),
        desc.is_sorted_by_key(|x| x % 10),
        empty_s.is_sorted_by(|a, b| a < b)
    );

    let mut stk: Vec<i64> = vec![3, 8, 15, 22];
    let p1 = stk.pop_if(|x| *x > 10).unwrap_or(-1);
    let p2 = stk.pop_if(|x| *x > 10).unwrap_or(-1);
    let p3 = stk
        .pop_if(|x| {
            *x += 1;
            *x > 10
        })
        .unwrap_or(-1);
    let mut empty_v: Vec<i64> = Vec::new();
    let p4 = empty_v.pop_if(|x| *x > 0).unwrap_or(-1);
    println!("popif:{}:{}:{}:{}:{}:{}", p1, p2, p3, p4, stk.len(), stk[1]);
}

fn demo_iters() {
    let toks = ["10", "25", "nope", "99"];
    let parsed: Vec<i64> = toks.iter().map_while(|s| s.parse::<i64>().ok()).collect();
    println!("mw:{}:{}:{}", parsed.len(), parsed[0], parsed[1]);

    let rn_sum: i64 = repeat_n(7i64, 5).sum();
    let rn_strs: Vec<String> = repeat_n(String::from("ok"), 3).collect();
    let rn_zero: usize = repeat_n(9i64, 0).count();
    let rn_zip: i64 = repeat_n(10i64, 4).zip(1i64..10).map(|(a, b)| a + b).sum();
    println!("repn:{}:{}:{}:{}:{}", rn_sum, rn_strs.len(), rn_strs[2], rn_zero, rn_zip);

    let mut bm: BTreeMap<i64, String> = BTreeMap::new();
    bm.insert(30, String::from("c"));
    bm.insert(10, String::from("a"));
    bm.insert(20, String::from("b"));
    let bm2 = bm.clone();
    let bk: Vec<i64> = bm.into_keys().rev().collect();
    let bv: Vec<String> = bm2.into_values().collect();
    println!("bm:{},{},{}:{},{},{}", bk[0], bk[1], bk[2], bv[0], bv[1], bv[2]);

    let mut hm: HashMap<i64, i64> = HashMap::new();
    hm.insert(3, 30);
    hm.insert(1, 10);
    hm.insert(2, 20);
    let hm2 = hm.clone();
    let mut hk: Vec<i64> = hm.into_keys().collect();
    hk.sort();
    let hv_sum: i64 = hm2.into_values().sum();
    println!("hm:{},{},{}:{}", hk[0], hk[1], hk[2], hv_sum);

    let cyc1: Vec<i64> = [1i64, 2, 3].iter().copied().cycle().take(8).collect();
    let cyc2: Vec<i64> = (0i64..3).cycle().skip(2).take(5).collect();
    let cyc3: String = "ab".chars().cycle().take(5).collect();
    let cyc4: Vec<i64> = (0i64..2).chain(10i64..12).cycle().take(7).collect();
    let empty_arr: [i64; 0] = [];
    let cyc_empty: usize = empty_arr.iter().copied().cycle().take(5).count();
    let mut cyc_for: i64 = 0;
    let mut cnt: i64 = 0;
    for v in (1i64..=3).cycle() {
        cyc_for += v;
        cnt += 1;
        if cnt == 7 {
            break;
        }
    }
    println!(
        "cyc:{}:{}:{}:{}:{}:{}",
        cyc1.iter().copied().sum::<i64>(),
        cyc2[0] * 10 + cyc2[4],
        cyc3,
        cyc4.iter().copied().sum::<i64>(),
        cyc_empty,
        cyc_for
    );
}

fn main() {
    demo_derive_ord();
    demo_transcendental_math();
    demo_combinators_and_cmp();
    demo_slices_and_pop_if();
    demo_iters();
}
