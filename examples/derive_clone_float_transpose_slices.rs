// Milestone 40 Showcase:
//   - `#[derive(Clone)]` (structs, tuple structs, unit structs, enums w/ discriminants & owned payloads)
//   - `Option`/`Result` & primitive `.clone()`, `Option<Result<T, E>>::transpose()` / `Result<Option<T>, E>::transpose()`
//   - `std::f64::consts::*` & IEEE-754 `f64` math/classification (`is_nan`, `is_infinite`, `is_finite`,
//     `is_sign_positive`, `is_sign_negative`, `signum`, `fract`, `recip`, `copysign`, `to_degrees`,
//     `to_radians`, `powi`, `total_cmp`)
//   - `std::mem::take` & `std::mem::drop` / prelude `drop`
//   - Slice/Vec/Str ergonomics: `slice::{first, last, first_mut, last_mut, split_first_mut, split_last_mut}`,
//     `clone_from_slice` on `#[derive(Clone)]` types, `Vec::retain_mut`, `str::is_char_boundary`,
//     `str::{strip_prefix(char), strip_suffix(char)}`, `str::split_inclusive`, `str::split_ascii_whitespace`

use std::cmp::Ordering;
use std::f64::consts::{E, FRAC_PI_2, LN_2, PI, SQRT_2, TAU};
use std::mem;

#[derive(Clone, Default)]
struct Tag {
    key: String,
    weight: i64,
}

#[derive(Clone, Default)]
struct Profile {
    name: String,
    scores: Vec<i64>,
    alias: Option<String>,
    tag: Tag,
}

#[derive(Clone, Default)]
struct PairWrap(String, i64);

#[derive(Clone, Default)]
struct Marker;

#[derive(Clone)]
enum Status {
    Ok = 200,
    NotFound = 404,
}

#[derive(Clone)]
enum Packet {
    Ping,
    Pong,
    Metric(i64, f64),
    Payload(String, Tag),
}

fn packet_code(p: &Packet) -> String {
    match p {
        Packet::Ping => String::from("ping"),
        Packet::Pong => String::from("pong"),
        Packet::Metric(n, x) => format!("m:{}:{}", n, x.to_bits()),
        Packet::Payload(s, t) => format!("p:{}:{}:{}", s, t.key, t.weight),
    }
}

fn ord_tag(o: Ordering) -> &'static str {
    match o {
        Ordering::Less => "L",
        Ordering::Equal => "E",
        Ordering::Greater => "G",
    }
}

fn demo_derive_clone() {
    let mut p1 = Profile {
        name: String::from("eris"),
        scores: vec![10, 20, 30],
        alias: Some(String::from("gpu")),
        tag: Tag { key: String::from("v40"), weight: 99 },
    };
    let mut p2 = p1.clone();
    p2.name.push_str("-clone");
    p2.scores.push(40);
    p2.tag.key.push('!');
    p2.tag.weight = 123;
    let _cleared_alias = mem::take(&mut p1.alias);
    let pw1 = PairWrap(String::from("wrap"), 5);
    let mut pw2 = pw1.clone();
    pw2.0.push_str("2");
    pw2.1 += 10;
    let _mk = Marker.clone();

    let st = Status::NotFound.clone();
    let st_ok = Status::Ok.clone();
    let pk1 = Packet::Payload(String::from("msg"), Tag { key: String::from("k1"), weight: 3 });
    let pk2 = pk1.clone();
    let pk_ping = Packet::Ping.clone();
    let pk_pong = Packet::Pong.clone();
    let pk_met = Packet::Metric(7, 2.5).clone();
    println!(
        "derive: p1={}({}):{}:{} p2={}({}):{}:{} pw={}/{}:{} st={}/{} pk={}|{}|{}|{}|{}",
        p1.name,
        p1.scores.len(),
        p1.tag.key,
        p1.alias.is_none(),
        p2.name,
        p2.scores.len(),
        p2.tag.key,
        p2.alias.clone().unwrap_or_default(),
        pw1.0,
        pw2.0,
        pw2.1,
        st_ok as i64,
        st as i64,
        packet_code(&pk1),
        packet_code(&pk2),
        packet_code(&pk_ping),
        packet_code(&pk_pong),
        packet_code(&pk_met),
    );

    let opt_s: Option<String> = Some(String::from("opt"));
    let opt_s2 = opt_s.clone();
    let res_s: Result<String, i64> = Ok(String::from("okv"));
    let res_s2 = res_s.clone();
    let res_e: Result<String, String> = Err(String::from("errv"));
    let res_e2 = res_e.clone();
    let prim_x: i64 = 77;
    let prim_r: &i64 = &prim_x;
    let prim_b: bool = true;
    let mut dst_tags = [Tag::default(), Tag::default()];
    let src_tags = [Tag { key: String::from("a"), weight: 1 }, Tag { key: String::from("b"), weight: 2 }];
    dst_tags.clone_from_slice(&src_tags);
    dst_tags[0].key.push_str("X");
    println!(
        "clone: opt={}/{} res={}/{}/{} prim={} pb={} sl={}/{}:{}/{}",
        opt_s.unwrap(),
        opt_s2.unwrap(),
        res_s.unwrap(),
        res_s2.unwrap(),
        format!("{}:{}", res_e.unwrap_err(), res_e2.unwrap_err()),
        prim_r.clone() + prim_x.clone(),
        prim_b.clone(),
        src_tags[0].key,
        dst_tags[0].key,
        src_tags[1].key,
        dst_tags[1].weight,
    );
}

fn demo_f64_math() {
    let c_bits = PI.to_bits()
        ^ TAU.to_bits()
        ^ E.to_bits()
        ^ SQRT_2.to_bits()
        ^ FRAC_PI_2.to_bits()
        ^ LN_2.to_bits()
        ^ std::f64::consts::FRAC_1_PI.to_bits()
        ^ std::f64::consts::LOG10_2.to_bits();
    let pos_zero = 0.0f64;
    let neg_zero = -0.0f64;
    let pos_inf = 1.0f64 / 0.0f64;
    let neg_inf = -1.0f64 / 0.0f64;
    let nan = 0.0f64 / 0.0f64;
    println!(
        "f64_cls: c={} nan={}/{}/{} inf={}/{}/{} fin={}/{}/{} sp={}/{}/{} sn={}/{}/{}",
        c_bits,
        nan.is_nan(),
        pos_inf.is_nan(),
        pos_zero.is_nan(),
        pos_inf.is_infinite(),
        neg_inf.is_infinite(),
        nan.is_infinite(),
        (3.5f64).is_finite(),
        pos_inf.is_finite(),
        nan.is_finite(),
        pos_zero.is_sign_positive(),
        neg_zero.is_sign_positive(),
        (-2.5f64).is_sign_positive(),
        pos_zero.is_sign_negative(),
        neg_zero.is_sign_negative(),
        neg_inf.is_sign_negative(),
    );
    println!(
        "f64_ops: sgn={}/{}/{}/{} frac={}/{} rec={} cs={}/{} deg={} rad={} pow={}/{}/{}/{}",
        (3.5f64).signum().to_bits(),
        (-3.5f64).signum().to_bits(),
        neg_zero.signum().to_bits(),
        nan.signum().is_nan(),
        (3.75f64).fract().to_bits(),
        (-3.75f64).fract().to_bits(),
        (4.0f64).recip().to_bits(),
        (5.5f64).copysign(-1.0).to_bits(),
        (-5.5f64).copysign(0.0).to_bits(),
        PI.to_degrees().to_bits(),
        (180.0f64).to_radians().to_bits(),
        (2.0f64).powi(10).to_bits(),
        (2.0f64).powi(-3).to_bits(),
        (-3.0f64).powi(0).to_bits(),
        (-2.0f64).powi(5).to_bits(),
    );

    let mut floats: Vec<f64> = vec![nan, 1.0, neg_zero, pos_inf, -1.0, pos_zero, neg_inf];
    floats.sort_by(|a, b| a.total_cmp(b));
    let mut f_ord = String::new();
    for (idx, &f) in floats.iter().enumerate() {
        if idx > 0 {
            f_ord.push(',');
        }
        if f.is_nan() {
            f_ord.push_str("NaN");
        } else {
            f_ord.push_str(format!("{}", f.to_bits()).as_str());
        }
    }
    println!(
        "f64_cmp: {}|{}|{}|{}",
        ord_tag(neg_zero.total_cmp(&pos_zero)),
        ord_tag(pos_zero.total_cmp(&neg_zero)),
        ord_tag(pos_inf.total_cmp(&nan)),
        f_ord,
    );
}

fn demo_transpose_and_mem() {
    let or_some_ok: Option<Result<i64, &str>> = Some(Ok(42));
    let or_some_err: Option<Result<i64, &str>> = Some(Err("boom"));
    let or_none: Option<Result<i64, &str>> = None;
    let ro_ok_some: Result<Option<i64>, &str> = Ok(Some(99));
    let ro_ok_none: Result<Option<i64>, &str> = Ok(None);
    let ro_err: Result<Option<i64>, &str> = Err("fail");
    let t1 = or_some_ok.transpose().map(|o| o.unwrap_or(-1)).unwrap_or(-2);
    let t2 = or_some_err.transpose().unwrap_err();
    let t3 = or_none.transpose().unwrap().is_none();
    let t4 = ro_ok_some.transpose().unwrap().unwrap();
    let t5 = ro_ok_none.transpose().is_none();
    let t6 = ro_err.transpose().unwrap().unwrap_err();
    println!("transpose: {} {} {} {} {} {}", t1, t2, t3, t4, t5, t6);

    let mut ms = String::from("taken");
    let taken_s = mem::take(&mut ms);
    let mut mv: Vec<i64> = vec![7, 8, 9];
    let taken_v = std::mem::take(&mut mv);
    let mut mtag = Tag { key: String::from("old"), weight: 55 };
    let taken_t = mem::take(&mut mtag);
    let mut mopt: Option<i64> = Some(123);
    let taken_o = mem::take(&mut mopt);
    let mut mnum: i64 = 999;
    let taken_n = mem::take(&mut mnum);
    let dropped_s = String::from("bye");
    drop(dropped_s);
    let dropped_v: Vec<i64> = vec![1, 2];
    std::mem::drop(dropped_v);
    println!(
        "mem: s={}/{} v={}/{} t={}:{}/{}:{} o={}/{} n={}/{}",
        taken_s,
        ms.len(),
        taken_v.len(),
        mv.len(),
        taken_t.key,
        taken_t.weight,
        mtag.key.len(),
        mtag.weight,
        taken_o.unwrap(),
        mopt.is_none(),
        taken_n,
        mnum,
    );
}

fn demo_slice_vec() {
    let mut arr = [10i64, 20, 30, 40];
    let f0 = *arr.first().unwrap();
    let l0 = *arr.last().unwrap();
    if let Some(x) = arr.first_mut() {
        *x += 5;
    }
    if let Some(x) = arr.last_mut() {
        *x += 7;
    }
    let mut sfm_sum = 0i64;
    if let Some((head, tail)) = arr.split_first_mut() {
        *head *= 2;
        tail[0] += 1;
        sfm_sum = *head + tail[0] + tail[1] + tail[2];
    }
    let mut slm_sum = 0i64;
    if let Some((last, init)) = arr.split_last_mut() {
        *last += 100;
        init[1] += 2;
        slm_sum = *last + init[0] + init[1] + init[2];
    }
    let empty_sl: &[i64] = &arr[0..0];
    let mut empty_v: Vec<i64> = Vec::new();
    let e0 = empty_sl.first().is_none();
    let e1 = empty_sl.last().is_none();
    let e2 = empty_v.first_mut().is_none();
    let e3 = empty_v.split_first_mut().is_none();
    let e4 = empty_v.split_last_mut().is_none();

    let mut rv: Vec<i64> = vec![1, 2, 3, 4, 5, 6];
    rv.retain_mut(|x| {
        *x *= 3;
        *x % 2 == 0
    });
    let mut rvs: Vec<String> = vec![String::from("a"), String::from("bb"), String::from("ccc")];
    rvs.retain_mut(|s| {
        s.push('!');
        s.len() >= 3
    });
    let rvs_fmt = format!("{}:{}:{}:{}", rv[0], rv[1], rv[2], rvs.join("|"));
    println!(
        "slice_vec: fl={}/{} sfm={} slm={} arr={},{},{},{} emp={}/{}/{}/{}/{} rv={} rvs={}",
        f0,
        l0,
        sfm_sum,
        slm_sum,
        arr[0],
        arr[1],
        arr[2],
        arr[3],
        e0,
        e1,
        e2,
        e3,
        e4,
        rv.len(),
        rvs_fmt,
    );
}

fn demo_str() {
    let utf = "aé🦀z";
    let mut bnd = String::new();
    for i in 0usize..=utf.len() + 1 {
        bnd.push(if utf.is_char_boundary(i) { '1' } else { '0' });
    }
    let sp1 = utf.strip_prefix('a').unwrap_or("NONE");
    let sp2 = utf.strip_prefix('x').unwrap_or("NONE");
    let sp3 = "🦀hi".strip_prefix('🦀').unwrap_or("NONE");
    let ss1 = utf.strip_suffix('z').unwrap_or("NONE");
    let ss2 = "hié".strip_suffix('é').unwrap_or("NONE");
    let ss3 = "".strip_suffix('a').unwrap_or("NONE");

    let si1: Vec<&str> = "a,b,".split_inclusive(',').collect();
    let si2: Vec<&str> = "a,b".split_inclusive(',').collect();
    let si3: Vec<&str> = "".split_inclusive(',').collect();
    let si4: Vec<&str> = ",".split_inclusive(',').collect();
    let si5: Vec<&str> = "a--b--".split_inclusive("--").collect();
    let si6: Vec<&str> = "ab".split_inclusive("").collect();
    let si7: Vec<&str> = "".split_inclusive("").collect();

    let aw1: Vec<&str> = " \t\n\x0c\r \u{00a0}hi  there\t ".split_ascii_whitespace().collect();
    let aw2: Vec<&str> = " \t\r\n ".split_ascii_whitespace().collect();
    println!(
        "str: bnd={} sp={}/{}/{} ss={}/{}/{} si={}|{}|{}|{}|{}|{}|{} aw={}|{}",
        bnd,
        sp1,
        sp2,
        sp3,
        ss1,
        ss2,
        ss3,
        si1.join("/"),
        si2.join("/"),
        si3.len(),
        si4.join("/"),
        si5.join("/"),
        si6.join("/"),
        si7.len(),
        aw1.join("/"),
        aw2.len(),
    );
}

fn main() {
    demo_derive_clone();
    demo_f64_math();
    demo_transpose_and_mem();
    demo_slice_vec();
    demo_str();
}
