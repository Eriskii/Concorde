//! Milestone 46 Real-Rust Showcase #39:
//! - `std::fmt` scientific float notation (`{:e}`, `{:E}`, `{:.Ne}`, `{:.NE}`, `{:+.Ne}`, `{:0W.Ne}`,
//!   `NaN`/`inf`/`-inf`/`-0.0`, ties-to-even rounding, subnormal `5e-324`, `f64::MIN_POSITIVE`, `1e100`)
//! - Collection `{:?}` (`VecDeque`, `BTreeSet`, `BTreeMap` in deterministic sorted order)
//! - `const fn` / `pub const fn` (free functions, generics, `impl` methods)
//! - `bool::then` (lazy) & `bool::then_some` (eager)
//! - `Iterator::{eq, ne, lt, le, gt, ge, cmp}` across slices, ranges, mapped chains, reversed iters, `chars()`, & `Ord` structs
//! - `slice::{chunk_by, splitn, rsplitn}`
//! - `BTreeMap::{first_key_value, last_key_value, get_key_value, pop_first, pop_last}` & `HashMap::get_key_value`
//! - `Vec::splice(range, replace)` (statement, iterator, `.rev()`, iterator-source replacement, and `Vec<String>`)

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Point {
    x: i64,
    y: i64,
}

impl Point {
    pub const fn new(x: i64, y: i64) -> Self {
        Self { x, y }
    }
    pub const fn manhattan(&self) -> i64 {
        let ax = if self.x < 0 { -self.x } else { self.x };
        let ay = if self.y < 0 { -self.y } else { self.y };
        ax + ay
    }
}

const fn fib_const(n: i64) -> i64 {
    if n <= 1 {
        return n;
    }
    let mut a: i64 = 0;
    let mut b: i64 = 1;
    let mut i: i64 = 1;
    while i < n {
        let c = a + b;
        a = b;
        b = c;
        i += 1;
    }
    b
}

pub const fn clamp_val(x: i64, lo: i64, hi: i64) -> i64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

const fn swap_pair<A, B>(a: A, b: B) -> (B, A) {
    (b, a)
}

fn bump(cnt: &mut i64, v: i64) -> i64 {
    *cnt += 1;
    v
}

fn main() {
    // 1. Scientific float notation (`{:e}`, `{:E}`, `{:.Ne}`, `{:.NE}`, `{:+.Ne}`, `{:0W.Ne}`, fill/align)
    let vals: [f64; 10] = [0.0, -0.0, 1.0, 1234.5, 0.005, 1000.0, -9.995, 2.5, 3.5, 1e100];
    for &x in vals.iter() {
        println!("sci: {:e} | {:E} | {:.2e} | {:.0E} | {:+.2e} | {:011.2e} | {:*>12.2e}", x, x, x, x, x, x, x);
    }
    let specials: [f64; 5] = [f64::MIN_POSITIVE, f64::from_bits(1), f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
    for &x in specials.iter() {
        println!("spec: {:e} | {:E} | {:.3e} | {:+e} | {:09.2e}", x, x, x, x, x);
    }

    // 2. Collection `{:?}`: `VecDeque`, `BTreeSet`, `BTreeMap`
    let mut dq: VecDeque<i64> = VecDeque::new();
    dq.push_back(10);
    dq.push_back(20);
    dq.push_front(5);
    let _ = dq.pop_front();
    dq.push_back(30);
    dq.push_front(1);
    let mut bs: BTreeSet<i64> = BTreeSet::new();
    bs.insert(40);
    bs.insert(10);
    bs.insert(30);
    bs.insert(20);
    let mut bm: BTreeMap<&str, i64> = BTreeMap::new();
    bm.insert("zebra", 3);
    bm.insert("apple", 1);
    bm.insert("mango", 2);
    let mut bm_s: BTreeMap<i64, String> = BTreeMap::new();
    bm_s.insert(20, String::from("twenty"));
    bm_s.insert(10, String::from("ten"));
    println!("col_dbg: dq={:?} bs={:?} bm={:?} bm_s={:?}", dq, bs, bm, bm_s);

    // 3. `const fn` / `pub const fn` & `bool::then` / `bool::then_some`
    let p1 = Point::new(-3, 7);
    let sw = swap_pair(10i64, "hi");
    println!(
        "const_fn: fib10={} clamp=({},{},{}) pt={:?} manh={} swap={:?}",
        fib_const(10),
        clamp_val(-5, 0, 10),
        clamp_val(6, 0, 10),
        clamp_val(99, 0, 10),
        p1,
        p1.manhattan(),
        sw
    );
    let mut lazy_cnt: i64 = 0;
    let t_true = (5i64 > 2).then(|| bump(&mut lazy_cnt, 42));
    let t_false = (5i64 < 2).then(|| bump(&mut lazy_cnt, 99));
    let mut eager_cnt: i64 = 0;
    let s_true = (3i64 == 3).then_some(bump(&mut eager_cnt, 7));
    let s_false = (3i64 == 4).then_some(bump(&mut eager_cnt, 8));
    let chain_t = (10i64 > 0).then(|| 15i64).map(|v| v * 2).unwrap_or(-1);
    let chain_f = (10i64 < 0).then(|| 15i64).map(|v| v * 2).unwrap_or(-1);
    println!(
        "bool_then: {:?} {:?} lazy_cnt={} | {:?} {:?} eager_cnt={} | chain=({},{})",
        t_true, t_false, lazy_cnt, s_true, s_false, eager_cnt, chain_t, chain_f
    );

    // 4. `Iterator::{eq, ne, lt, le, gt, ge, cmp}`
    let a = [1i64, 2, 3];
    let b = [1i64, 2, 3];
    let c = [1i64, 2, 4];
    let d = [1i64, 2];
    let rev_b = [3i64, 2, 1];
    println!(
        "iter_cmp_slice: eq=({},{},{}) ne=({},{}) cmp=({:?},{:?},{:?},{:?}) rel=({},{},{},{})",
        a.iter().eq(b.iter()),
        a.iter().eq(c.iter()),
        a.iter().eq(d.iter()),
        a.iter().ne(c.iter()),
        a.iter().ne(b.iter()),
        a.iter().cmp(b.iter()),
        a.iter().cmp(c.iter()),
        c.iter().cmp(a.iter()),
        a.iter().cmp(d.iter()),
        a.iter().lt(c.iter()),
        a.iter().le(b.iter()),
        c.iter().gt(a.iter()),
        a.iter().ge(d.iter()),
    );
    let map_eq = (1i64..=5).map(|x| x * 2).eq((2i64..=10).step_by(2));
    let rev_eq = a.iter().eq(rev_b.iter().rev());
    let range_eq = a.iter().copied().eq(1i64..4);
    let char_lt = "abc".chars().lt("abd".chars());
    let char_cmp = "abc".chars().cmp("ab".chars());
    let pts_a = [Point::new(1, 2), Point::new(1, 5)];
    let pts_b = [Point::new(1, 2), Point::new(2, 0)];
    println!(
        "iter_cmp_adv: map_eq={} rev_eq={} range_eq={} char_lt={} char_cmp={:?} pts_eq={} pts_cmp={:?}",
        map_eq,
        rev_eq,
        range_eq,
        char_lt,
        char_cmp,
        pts_a.iter().eq(pts_a.iter()),
        pts_a.iter().cmp(pts_b.iter()),
    );

    // 5. `slice::{chunk_by, splitn, rsplitn}`
    let runs = [1i64, 2, 2, 5, 3, 4, 1, 1, 9];
    let asc_lens: Vec<usize> = runs.chunk_by(|a, b| a <= b).map(|c| c.len()).collect();
    let mut eq_chunks: Vec<Vec<i64>> = Vec::new();
    for ch in runs.chunk_by(|a, b| a == b) {
        let mut cur: Vec<i64> = Vec::new();
        for &v in ch.iter() {
            cur.push(v);
        }
        eq_chunks.push(cur);
    }
    let empty_sl: &[i64] = &[];
    let empty_cb = empty_sl.chunk_by(|a, b| a == b).count();
    println!("chunk_by: asc_lens={:?} eq_chunks={:?} empty={}", asc_lens, eq_chunks, empty_cb);

    let sp_data = [10i64, 0, 20, 0, 30];
    let sn0 = sp_data.splitn(0, |&x| x == 0).count();
    let sn2: Vec<usize> = sp_data.splitn(2, |&x| x == 0).map(|s| s.len()).collect();
    let rsn2: Vec<usize> = sp_data.rsplitn(2, |&x| x == 0).map(|s| s.len()).collect();
    let mut sn2_vals: Vec<i64> = Vec::new();
    for part in sp_data.splitn(2, |&x| x == 0) {
        let sum: i64 = part.iter().copied().sum();
        sn2_vals.push(sum);
    }
    let mut rsn2_vals: Vec<i64> = Vec::new();
    for part in sp_data.rsplitn(2, |&x| x == 0) {
        let sum: i64 = part.iter().copied().sum();
        rsn2_vals.push(sum);
    }
    let edge_lead = [0i64, 10];
    let edge_trail = [10i64, 0];
    let lead_r: Vec<usize> = edge_lead.rsplitn(3, |&x| x == 0).map(|s| s.len()).collect();
    let trail_f: Vec<usize> = edge_trail.splitn(3, |&x| x == 0).map(|s| s.len()).collect();
    let emp_sn1 = empty_sl.splitn(1, |&x| x == 0).count();
    let emp_rsn0 = empty_sl.rsplitn(0, |&x| x == 0).count();
    println!(
        "splitn: sn0={} sn2={:?}/{:?} rsn2={:?}/{:?} lead_r={:?} trail_f={:?} emp=({},{})",
        sn0, sn2, sn2_vals, rsn2, rsn2_vals, lead_r, trail_f, emp_sn1, emp_rsn0
    );

    // 6. `BTreeMap::{first_key_value, last_key_value, get_key_value, pop_first, pop_last}` & `HashMap::get_key_value`
    let mut empty_bm: BTreeMap<i64, i64> = BTreeMap::new();
    println!("bm_empty_ref: {:?} {:?}", empty_bm.first_key_value(), empty_bm.last_key_value());
    let ep1 = empty_bm.pop_first();
    let ep2 = empty_bm.pop_last();
    println!("bm_empty_pop: {:?} {:?}", ep1, ep2);
    let mut bm2: BTreeMap<i64, String> = BTreeMap::new();
    bm2.insert(30, String::from("thirty"));
    bm2.insert(10, String::from("ten"));
    bm2.insert(20, String::from("twenty"));
    println!(
        "bm_kv: first={:?} last={:?} hit={:?} miss={:?}",
        bm2.first_key_value(),
        bm2.last_key_value(),
        bm2.get_key_value(&20),
        bm2.get_key_value(&99)
    );
    let pf = bm2.pop_first();
    let pl = bm2.pop_last();
    let p_rem = bm2.pop_first();
    let p_end = bm2.pop_last();
    println!("bm_pop: {:?} {:?} {:?} {:?} len={}", pf, pl, p_rem, p_end, bm2.len());

    let mut hm: HashMap<&str, i64> = HashMap::new();
    hm.insert("alpha", 11);
    hm.insert("beta", 22);
    println!("hm_kv: hit={:?} miss={:?}", hm.get_key_value(&"beta"), hm.get_key_value(&"gamma"));

    // 7. `Vec::splice`
    let mut v: Vec<i64> = vec![1, 2, 3, 4, 5];
    let r1: Vec<i64> = v.splice(1..3, [100, 200, 300, 400]).collect();
    let r2: Vec<i64> = v.splice(2..=4, [99]).collect();
    let r3: Vec<i64> = v.splice(1..1, 7i64..10).collect();
    let src_extra = [5i64, 6];
    let r4: Vec<i64> = v.splice(0..2, src_extra.iter().copied().map(|x| x * 10)).collect();
    v.splice(2..3, [777]);
    let mut r5_rev: Vec<i64> = Vec::new();
    for x in v.splice(..2, [5, 6]).rev() {
        r5_rev.push(x);
    }
    let empty_rep: [i64; 0] = [];
    let r6: Vec<i64> = v.splice(4.., empty_rep).collect();
    println!("splice_i64: v={:?} r1={:?} r2={:?} r3={:?} r4={:?} r5_rev={:?} r6={:?}", v, r1, r2, r3, r4, r5_rev, r6);

    let mut vs: Vec<String> = vec![String::from("a"), String::from("b"), String::from("c")];
    let rs: Vec<String> = vs.splice(1..2, vec![String::from("X"), String::from("Y")]).collect();
    println!("splice_str: vs={:?} rs={:?}", vs, rs);
}
