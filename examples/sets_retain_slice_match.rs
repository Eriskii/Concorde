// Milestone 36 Showcase #34:
// HashSet & BTreeSet set algebra/predicates, HashMap/BTreeMap/HashSet/BTreeSet `.retain()`,
// `.collect()` into sets & maps, HashMap/HashSet iteration, slice prefix/suffix & `rsplit`/`split_inclusive`,
// `String::drain` / `String::replace_range`, `str::match_indices`, and `Iterator::{min_by, max_by}`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

#[derive(Clone, Copy)]
struct Task {
    id: i64,
    prio: i64,
}

fn print_i64_slice(tag: &str, xs: &[i64]) {
    print!("{}:[", tag);
    let mut i: usize = 0;
    while i < xs.len() {
        if i > 0 {
            print!(",");
        }
        print!("{}", xs[i]);
        i += 1;
    }
    println!("]");
}

fn test_sets_algebra_and_retain() {
    // 1. BTreeSet predicates, sorted set algebra, collect, and retain
    let a: BTreeSet<i64> = [10i64, 20, 30, 40].iter().copied().collect();
    let b: BTreeSet<i64> = [30i64, 40, 50, 60].iter().copied().collect();
    let sub: BTreeSet<i64> = [20i64, 40].iter().copied().collect();
    let disj: BTreeSet<i64> = [100i64, 200].iter().copied().collect();
    let empty: BTreeSet<i64> = BTreeSet::new();

    println!(
        "bs_pred:{},{},{},{},{},{},{},{}",
        sub.is_subset(&a),
        a.is_subset(&sub),
        a.is_superset(&sub),
        sub.is_superset(&a),
        a.is_disjoint(&b),
        a.is_disjoint(&disj),
        empty.is_subset(&a),
        empty.is_disjoint(&a)
    );

    let bs_u: Vec<i64> = a.union(&b).copied().collect();
    let bs_i: Vec<i64> = a.intersection(&b).copied().collect();
    let bs_d: Vec<i64> = a.difference(&b).copied().collect();
    let bs_s: Vec<i64> = a.symmetric_difference(&b).copied().collect();
    let bs_eu: Vec<i64> = empty.union(&b).copied().collect();
    print_i64_slice("bs_u", bs_u.as_slice());
    print_i64_slice("bs_i", bs_i.as_slice());
    print_i64_slice("bs_d", bs_d.as_slice());
    print_i64_slice("bs_s", bs_s.as_slice());
    print_i64_slice("bs_eu", bs_eu.as_slice());

    let mut bs_r: BTreeSet<i64> = a.union(&b).copied().collect();
    bs_r.retain(|&x| x >= 20 && x <= 50 && x != 30);
    let bs_r_vec: Vec<i64> = bs_r.iter().copied().collect();
    print_i64_slice("bs_ret", bs_r_vec.as_slice());

    // 2. HashSet predicates, set algebra, iteration, collect, and retain
    let ha: HashSet<i64> = [1i64, 2, 3, 4].iter().copied().collect();
    let hb: HashSet<i64> = [3i64, 4, 5, 6].iter().copied().collect();
    let hsub: HashSet<i64> = [2i64, 4].iter().copied().collect();
    let hdisj: HashSet<i64> = [9i64, 10].iter().copied().collect();
    println!(
        "hs_pred:{},{},{},{},{}",
        hsub.is_subset(&ha),
        ha.is_superset(&hsub),
        ha.is_disjoint(&hb),
        ha.is_disjoint(&hdisj),
        ha.iter().copied().sum::<i64>()
    );
    // Collect into BTreeSet so printed order is 100% deterministic vs rustc
    let hs_u: BTreeSet<i64> = ha.union(&hb).copied().collect();
    let hs_i: BTreeSet<i64> = ha.intersection(&hb).copied().collect();
    let hs_d: BTreeSet<i64> = ha.difference(&hb).copied().collect();
    let hs_s: BTreeSet<i64> = ha.symmetric_difference(&hb).copied().collect();
    let hs_u_v: Vec<i64> = hs_u.iter().copied().collect();
    let hs_i_v: Vec<i64> = hs_i.iter().copied().collect();
    let hs_d_v: Vec<i64> = hs_d.iter().copied().collect();
    let hs_s_v: Vec<i64> = hs_s.iter().copied().collect();
    print_i64_slice("hs_u", hs_u_v.as_slice());
    print_i64_slice("hs_i", hs_i_v.as_slice());
    print_i64_slice("hs_d", hs_d_v.as_slice());
    print_i64_slice("hs_s", hs_s_v.as_slice());

    let mut hr: HashSet<i64> = (1i64..=8).collect();
    hr.retain(|&x| x % 2 == 0);
    let hr_sorted: BTreeSet<i64> = hr.iter().copied().collect();
    let hr_v: Vec<i64> = hr_sorted.iter().copied().collect();
    print_i64_slice("hs_ret", hr_v.as_slice());
}

fn test_maps_collect_iter_and_retain() {
    let mut hm: HashMap<i64, i64> = (1i64..=6).map(|k| (k, k * 10)).collect();
    let ksum: i64 = hm.keys().copied().sum();
    let vsum: i64 = hm.values().copied().sum();
    let kv_weighted: i64 = hm.iter().map(|(&k, &v)| k * v).sum();
    println!("hm_init:{},{},{},{}", hm.len(), ksum, vsum, kv_weighted);

    hm.retain(|&k, v| {
        *v += 5;
        k % 2 == 1
    });
    let hm_sorted: BTreeMap<i64, i64> = hm.iter().map(|(&k, &v)| (k, v)).collect();
    print!("hm_ret:");
    for (&k, &v) in hm_sorted.iter() {
        print!("({}:{})", k, v);
    }
    println!(" len={}", hm.len());

    let keys = [5i64, 1, 4, 2, 3];
    let vals = [50i64, 10, 40, 20, 30];
    let mut bm: BTreeMap<i64, i64> = keys.iter().copied().zip(vals.iter().copied()).collect();
    bm.retain(|&k, v| {
        *v *= 2;
        k >= 2 && k <= 4
    });
    print!("bm_ret:");
    for (&k, &v) in bm.iter() {
        print!("({}:{})", k, v);
    }
    println!(" len={}", bm.len());
}

fn test_slices_prefix_suffix_and_splits() {
    let arr = [10i64, 20, 30, 40, 50];
    let sl: &[i64] = &arr[..];
    let v: Vec<i64> = vec![10, 20, 30, 40, 50];
    let empty_sl: &[i64] = &[];

    println!(
        "sl_sw:{},{},{},{},{}",
        arr.starts_with(&[10, 20]),
        arr.starts_with(&[10, 99]),
        sl.starts_with(&[]),
        sl.ends_with(&[40, 50]),
        v.ends_with(&[10, 20, 30, 40, 50, 60])
    );

    let p1 = arr.strip_prefix(&[10, 20]).map(|r| r.len()).unwrap_or(99);
    let p2 = arr.strip_prefix(&[99]).map(|r| r.len()).unwrap_or(99);
    let p3 = v.strip_prefix(&[10, 20]).is_some_and(|r| r[0] == 30 && r.len() == 3);
    let s1 = sl.strip_suffix(&[40, 50]).map(|r| r[2]).unwrap_or(-1);
    let s2 = sl.strip_suffix(&[1, 2]).is_some();
    let s3 = sl.strip_prefix(&[]).map(|r| r.len()).unwrap_or(99);
    let b_ok = b"hello_world".starts_with(b"hello") && b"hello_world".ends_with(b"world");
    let b_mid = b"hello_world".strip_prefix(b"hello_").map(|r| r.len()).unwrap_or(0);
    // Confirm native &str methods still work identically alongside slice methods
    let str_ok =
        "foobar".starts_with("foo") && "foobar".ends_with("bar") && "foobar".strip_prefix("foo").unwrap_or("") == "bar";
    println!("sl_strip:{},{},{},{},{},{},{},{},{}", p1, p2, p3, s1, s2, s3, b_ok, b_mid, str_ok);

    let data = [1i64, 2, 0, 3, 0, 0, 4];
    print!("rsplit:");
    for chunk in data.rsplit(|&x| x == 0) {
        print!("[");
        let mut i: usize = 0;
        while i < chunk.len() {
            if i > 0 {
                print!(",");
            }
            print!("{}", chunk[i]);
            i += 1;
        }
        print!("]");
    }
    println!(" empty_cnt={}", empty_sl.rsplit(|&x| x == 0).count());

    let data2 = [1i64, 2, 0, 3, 0];
    print!("split_inc:");
    for chunk in data2.split_inclusive(|&x| x == 0) {
        print!("[");
        let mut i: usize = 0;
        while i < chunk.len() {
            if i > 0 {
                print!(",");
            }
            print!("{}", chunk[i]);
            i += 1;
        }
        print!("]");
    }
    println!(" empty_cnt={}", empty_sl.split_inclusive(|&x| x == 0).count());
}

fn test_strings_drain_replace_and_match_indices() {
    // 1. String::drain (range, rev, utf-8, standalone, full)
    let mut s = String::from("abcdefg");
    let d1: String = s.drain(1..4).collect();
    let d2: String = s.drain(1..=2).rev().collect();
    println!("s_drain:{},{},{}", d1, d2, s);

    let mut su = String::from("αβγδε");
    let du: String = su.drain(2..6).collect();
    let mut s_stmt = String::from("hello_world");
    s_stmt.drain(5..);
    println!("s_drain_u:{},{},{}", du, su, s_stmt);

    // 2. String::replace_range (shrink, grow, insert, .., ..b, ..=b, a.., UTF-8)
    let mut r = String::from("hello world");
    r.replace_range(5..11, "!");
    let r1 = r.as_str().to_string();
    r.replace_range(5..5, " rust");
    let r2 = r.as_str().to_string();
    r.replace_range(..5, "HI");
    let r3 = r.as_str().to_string();
    r.replace_range(2..=6, "_GPU");
    let r4 = r.as_str().to_string();
    r.replace_range(6.., "!!!");
    let r5 = r.as_str().to_string();
    r.replace_range(.., "done");
    let mut ru = String::from("aéb");
    ru.replace_range(1..3, "Ω");
    println!("s_rep:{},{},{},{},{},{},{}", r1, r2, r3, r4, r5, r, ru);

    // 3. str::match_indices (non-overlapping, char pat, UTF-8, empty pat)
    print!("mi1:");
    for (idx, m) in "ababa".match_indices("aba") {
        print!("({}:{})", idx, m);
    }
    print!(" mi2:");
    for (idx, m) in "banana".match_indices("an") {
        print!("({}:{})", idx, m);
    }
    print!(" mi3:");
    for (idx, m) in "a,b,c".match_indices(',') {
        print!("({}:{})", idx, m);
    }
    print!(" mi4:");
    for (idx, m) in "héllo é!".match_indices("é") {
        print!("({}:{})", idx, m);
    }
    print!(" mi5:");
    for (idx, m) in "aéb".match_indices("") {
        print!("({}:{})", idx, m.len());
    }
    println!(" mi_empty={}", "".match_indices("").count());
}

fn test_min_by_max_by() {
    let tasks = [
        Task { id: 1, prio: 5 },
        Task { id: 2, prio: 2 },
        Task { id: 3, prio: 9 },
        Task { id: 4, prio: 2 },
        Task { id: 5, prio: 9 },
        Task { id: 6, prio: 4 },
    ];
    let min_t: Option<Task> = tasks.iter().copied().min_by(|a, b| a.prio.cmp(&b.prio));
    let max_t: Option<Task> = tasks.iter().copied().max_by(|a, b| a.prio.cmp(&b.prio));
    let min_ref: Option<&Task> = tasks.iter().min_by(|a, b| a.prio.cmp(&b.prio));
    let max_ref: Option<&Task> = tasks.iter().max_by(|a, b| a.prio.cmp(&b.prio));
    let empty: [i64; 0] = [];
    let none_v: Option<i64> = empty.iter().copied().min_by(|a, b| a.cmp(b));
    let nums = [4i64, -7, 3, -7, 9, 9];
    let min_abs: Option<i64> = nums.iter().copied().min_by(|&a, &b| a.abs().cmp(&b.abs()));
    let max_abs: Option<i64> = nums.iter().copied().max_by(|&a, &b| a.abs().cmp(&b.abs()));
    let mt = min_t.unwrap();
    let xt = max_t.unwrap();
    let mr = min_ref.unwrap();
    let xr = max_ref.unwrap();
    println!(
        "minmax:min=({},{}) max=({},{}) rmin=({},{}) rmax=({},{}) none={} abs=({},{})",
        mt.id,
        mt.prio,
        xt.id,
        xt.prio,
        mr.id,
        mr.prio,
        xr.id,
        xr.prio,
        none_v.is_none(),
        min_abs.unwrap(),
        max_abs.unwrap()
    );
}

fn main() {
    test_sets_algebra_and_retain();
    test_maps_collect_iter_and_retain();
    test_slices_prefix_suffix_and_splits();
    test_strings_drain_replace_and_match_indices();
    test_min_by_max_by();
}
