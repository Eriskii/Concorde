#![allow(dead_code)]

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

#[derive(Debug, Clone)]
struct Point {
    x: i64,
    y: i64,
}

#[derive(Debug)]
struct Empty {}

#[derive(Debug)]
struct Marker;

#[derive(Debug)]
struct Pair(i64, String);

#[derive(Debug)]
enum Msg {
    Quit,
    Move(i64, i64),
    Say(String),
}

#[derive(Debug)]
struct Packet {
    tag: Marker,
    origin: Option<Point>,
    items: Vec<Msg>,
}

fn test_fmt_specs() {
    // 1. Float precision + ties-to-even rounding + special values
    println!(
        "f_prec: {:.0} {:.0} {:.0} {:.0} {:.1} {:.2} {:.2} {:.2} {:.6}",
        0.5f64, 1.5f64, 2.5f64, 3.5f64, 1.25f64, 1.005f64, 9.999f64, -42.125f64, 3.141592653589793f64
    );
    let nz: f64 = -0.0;
    let sn: f64 = 0.7f64.sin();
    let tiny: f64 = 0.0000123456;
    println!("f_misc: {:.2} {:.2} {:.8} {:.10}", 0.0f64, nz, sn, tiny);
    let nan_v: f64 = 0.0f64 / 0.0f64;
    let inf_v: f64 = 1.0f64 / 0.0f64;
    let ninf_v: f64 = -1.0f64 / 0.0f64;
    println!("f_spec: {:.2} {:+.2} {:+.2} {:+.2}", nan_v, nan_v, inf_v, ninf_v);
    println!("f_pad: [{:+08.2}] [{:>10.3}] [{:<10.2}] [{:*^11.2}]", 3.5f64, -12.3456f64, 7.1f64, 42.0f64);

    // 2. Radix formatting (hex, HEX, bin, oct, alt `#`, width, zero-pad, signed widths)
    let u: u64 = 255;
    let neg32: i32 = -1;
    let neg64: i64 = -1;
    let b8: u8 = 10;
    println!(
        "radix: {:x} {:X} {:#x} {:#X} {:08x} {:#010X} {:b} {:#010b} {:o} {:#o}",
        u, u, u, u, 48879u64, 48879u64, 42u64, 42u64, 64u64, 64u64
    );
    println!("radix_w: {:x} {:x} {:02x} {:#x}", neg32, neg64, b8, 0u64);

    // 3. Signed/unsigned decimal sign, width, zero-pad, align, fill
    println!(
        "int_pad: [{:+}] [{:+}] [{:+06}] [{:+06}] [{:>6}] [{:<6}] [{:^7}] [{:_^9}]",
        42i64, -7i64, 42i64, -7i64, 123i64, 123i64, 99i64, 0i64
    );

    // 4. Strings: width, align, fill, UTF-8 precision truncation
    let word = "hello";
    let utf = "αβγδ";
    println!("str_pad: [{:.3}] [{:>8.4}] [{:*^9}] [{:<6}] [{:.2}] [{:>5.2}]", word, word, "hi", "ok", utf, "café");

    // 5. Positional, explicit named, and Rust 2021 inline captured format args
    let pi: f64 = 3.14159;
    let hex: u64 = 0xAB;
    let s1 = format!("{1:04x}|{0:.2}", pi, hex);
    let s2 = format!("{a:.2}|{b:#X}", a = 1.25f64, b = 255u64);
    let s3 = format!("{pi:.3}|{hex:#06X}");
    println!("args: {} {} {}", s1, s2, s3);
}

fn test_derive_debug() {
    let f_whole: f64 = 2.0;
    let f_frac: f64 = 3.25;
    let ch_q: char = '\'';
    let ch_nl: char = '\n';
    let s_esc = String::from("a\"b\\c\nd\te");
    let ord = Ordering::Greater;
    println!("dbg_prim: {:?} {:?} {:?} {:?} {:?} {:?} {:?}", 42i64, true, f_whole, f_frac, ch_q, ch_nl, ord);
    println!("dbg_str: {:?} {:?}", "hi\n\"yo\"", s_esc);
    // Verify non-Copy String remained usable after `{:?}`
    println!("str_len_after: {}", s_esc.len());

    let o_some: Option<i64> = Some(77);
    let o_none: Option<i64> = None;
    let r_ok: Result<i64, &str> = Ok(9);
    let r_err: Result<i64, &str> = Err("bad");
    let v: Vec<i64> = vec![1, 2, 3];
    let arr: [i64; 3] = [4, 5, 6];
    let sl: &[i64] = &arr[1..3];
    let tup: (i64, bool, &str) = (10, false, "ok");
    println!("dbg_std: {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?}", o_some, o_none, r_ok, r_err, v, arr, sl, tup);
    println!("vec_len_after: {}", v.len());

    let pt = Point { x: 3, y: -4 };
    let em = Empty {};
    let mk = Marker;
    let pr = Pair(5, String::from("five"));
    let m1 = Msg::Quit;
    let m2 = Msg::Move(1, 2);
    let m3 = Msg::Say(String::from("hi"));
    println!("dbg_user: {:?} {:?} {:?} {:?} {:?} {:?} {:?}", pt, em, mk, pr, m1, m2, m3);
    println!("pair_after: {} {}", pr.0, pr.1.len());

    let origin_opt: Option<Point> = Some(pt.clone());
    let pkt = Packet {
        tag: Marker,
        origin: origin_opt,
        items: vec![Msg::Quit, Msg::Move(8, 9), Msg::Say(String::from("go"))],
    };
    println!("dbg_nested: {:?}", pkt);
    println!("dbg_padded: [{:>8?}] [{:*^8?}] [{:>6?}]", "hi", 42i64, 'a');
}

fn test_extend_collections() {
    // Vec::extend: range, array, iterator chain, and `.iter()` without `.copied()`
    let mut v: Vec<i64> = vec![1, 2];
    v.extend(3..6);
    v.extend([10, 20]);
    let extra: Vec<i64> = vec![5, 15, 25, 35];
    v.extend(extra.iter().filter(|&&x| x >= 15).map(|&x| x + 1));
    let tail: [i64; 2] = [100, 200];
    v.extend(tail.iter());
    println!("ext_vec: {:?}", v);

    // String::extend: chars array, `.chars()`, `&str` array, `.split()`, Vec<String>
    let mut s = String::from("hi");
    s.extend(['!', '?']);
    s.extend(" ok".chars());
    s.extend(["_", "ab"]);
    s.extend("x,y,z".split(","));
    let parts: Vec<String> = vec![String::from("-1"), String::from("-2")];
    s.extend(parts);
    println!("ext_str: {}", s);

    // VecDeque::extend
    let mut dq: VecDeque<i64> = VecDeque::new();
    dq.push_back(1);
    dq.extend([2, 3]);
    let mut dq2: VecDeque<i64> = VecDeque::new();
    dq2.push_back(4);
    dq2.push_back(5);
    dq.extend(dq2);
    let dq_vec: Vec<i64> = dq.iter().copied().collect();
    println!("ext_dq: {:?}", dq_vec);

    // HashSet::extend
    let mut hs: HashSet<i64> = HashSet::new();
    hs.insert(1);
    hs.extend([2, 3, 2]);
    let mut hs2: HashSet<i64> = HashSet::new();
    hs2.insert(3);
    hs2.insert(4);
    hs.extend(hs2);
    let mut hs_sorted: Vec<i64> = hs.iter().copied().collect();
    hs_sorted.sort();
    println!("ext_hs: {:?}", hs_sorted);

    // BTreeSet::extend
    let mut bs: BTreeSet<i64> = BTreeSet::new();
    bs.extend([5, 1, 3]);
    let mut bs2: BTreeSet<i64> = BTreeSet::new();
    bs2.extend([4, 2, 1]);
    bs.extend(bs2);
    let bs_vec: Vec<i64> = bs.iter().copied().collect();
    println!("ext_bs: {:?}", bs_vec);

    // HashMap::extend
    let mut hm: HashMap<i64, i64> = HashMap::new();
    hm.extend([(1, 10), (2, 20)]);
    let mut hm2: HashMap<i64, i64> = HashMap::new();
    hm2.insert(2, 200);
    hm2.insert(3, 300);
    hm.extend(hm2);
    let mut hm_pairs: Vec<(i64, i64)> = hm.iter().map(|(&k, &val)| (k, val)).collect();
    hm_pairs.sort_by_key(|p| p.0);
    println!("ext_hm: {:?}", hm_pairs);

    // BTreeMap::extend
    let mut bm: BTreeMap<i64, i64> = BTreeMap::new();
    bm.extend([(3, 30), (1, 10)]);
    let mut bm2: BTreeMap<i64, i64> = BTreeMap::new();
    bm2.insert(1, 111);
    bm2.insert(2, 222);
    bm.extend(bm2);
    let bm_pairs: Vec<(i64, i64)> = bm.iter().map(|(&k, &val)| (k, val)).collect();
    println!("ext_bm: {:?}", bm_pairs);
}

fn test_array_and_slice_methods() {
    // 1. [T; N]::map (pure, stateful, chained, type-changing)
    let sq = [1i64, 2, 3, 4].map(|x| x * x);
    let mut acc: i64 = 0;
    let prefix = [10i64, 20, 30].map(|x| {
        acc += x;
        acc
    });
    let chained = [1i64, 2, 3].map(|x| x + 1).map(|y| y * 10);
    let flags = [1i64, 5, 2, 9].map(|x| x > 3);
    println!("arr_map: {:?} {:?} {:?} {:?} acc={}", sq, prefix, chained, flags, acc);

    // 2. slice::fill_with (array, Vec, subslice)
    let mut p2 = [0i64; 5];
    let mut cur: i64 = 1;
    p2.fill_with(|| {
        let out = cur;
        cur *= 2;
        out
    });
    let mut v_fw: Vec<i64> = vec![0, 0, 0, 0];
    let mut step: i64 = 10;
    v_fw.fill_with(|| {
        step += 5;
        step
    });
    let mut sub_arr = [1i64, 2, 3, 4, 5];
    let mut k: i64 = 90;
    sub_arr[1..4].fill_with(|| {
        k += 1;
        k
    });
    println!("fill_with: {:?} {:?} {:?}", p2, v_fw, sub_arr);

    // 3. slice::swap_with_slice (arrays, Vecs, subslices)
    let mut a1 = [1i64, 2, 3];
    let mut b1 = [10i64, 20, 30];
    a1.swap_with_slice(&mut b1);
    let mut va: Vec<i64> = vec![100, 200, 300, 400];
    let mut vb: Vec<i64> = vec![7, 8, 9, 10];
    va[1..3].swap_with_slice(&mut vb[2..4]);
    println!("swap_sl: {:?} {:?} {:?} {:?}", a1, b1, va, vb);

    // 4. Vec::extend_from_within (all range forms + String)
    let mut ew: Vec<i64> = vec![10, 20, 30, 40];
    ew.extend_from_within(1..3);
    ew.extend_from_within(..=1);
    ew.extend_from_within(5..);
    ew.extend_from_within(..2);
    let mut ew_full: Vec<i64> = vec![1, 2, 3];
    ew_full.extend_from_within(..);
    let mut ws: Vec<String> = vec![String::from("aa"), String::from("bb"), String::from("cc")];
    ws.extend_from_within(0..2);
    println!("efw: {:?} {:?} {:?}", ew, ew_full, ws);

    // 5. chunks_exact(k).remainder() and rchunks_exact(k).remainder()
    let data = [1i64, 2, 3, 4, 5, 6, 7];
    let r1 = data.chunks_exact(3).remainder();
    let r2 = data.rchunks_exact(3).remainder();
    let r3 = data.chunks_exact(7).remainder();
    let r4 = data.rchunks_exact(7).remainder();
    let r5 = data.chunks_exact(10).remainder();
    let r6 = data.rchunks_exact(10).remainder();
    println!("rem: {:?} {:?} {:?} {:?} {:?} {:?}", r1, r2, r3, r4, r5, r6);
}

fn main() {
    test_fmt_specs();
    test_derive_debug();
    test_extend_collections();
    test_array_and_slice_methods();
}
