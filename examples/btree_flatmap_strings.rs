#![allow(unused)]

use std::collections::{BTreeMap, BTreeSet};

// Showcase #28: Ordered `BTreeMap` / `BTreeSet` (with sorted iterators),
// `Iterator::flat_map` & `.flatten()`, `Vec::retain`, and `str::{to_lowercase, to_uppercase, split_once, rsplit_once}`!

fn sum_btree_values(m: &BTreeMap<i64, i64>) -> i64 {
    m.values().copied().sum::<i64>()
}

fn test_btreemap() {
    // 1. Lexicographically sorted `&str` keys
    let mut scores: BTreeMap<&str, i64> = BTreeMap::new();
    let prev_none = scores.insert("cherry", 30);
    scores.insert("apple", 10);
    scores.insert("banana", 20);
    scores.insert("date", 40);
    let prev_some = scores.insert("banana", 25);

    if let Some(v) = scores.get_mut(&"apple") {
        *v += 5;
    }
    let got_date = scores.get(&"date").map(|&v| v * 2).unwrap_or(-1);
    let got_miss = scores.get(&"fig").map(|&v| v * 2).unwrap_or(-1);
    let rem_cherry = scores.remove(&"cherry").unwrap_or(-1);
    let rem_miss = scores.remove(&"cherry").unwrap_or(-1);

    // Sorted iteration: apple(15), banana(25), date(40)
    let mut kv_out = String::new();
    for (&k, &v) in scores.iter() {
        if !kv_out.is_empty() {
            kv_out.push(',');
        }
        kv_out.push_str(k);
        kv_out.push(':');
        kv_out.push_str(v.to_string().as_str());
    }
    let mut rev_keys = String::new();
    for &k in scores.keys().rev() {
        if !rev_keys.is_empty() {
            rev_keys.push('>');
        }
        rev_keys.push_str(k);
    }

    // 2. Integer-keyed BTreeMap (signed negatives + positives)
    let mut imap: BTreeMap<i64, i64> = BTreeMap::new();
    imap.insert(50, 5);
    imap.insert(-10, 1);
    imap.insert(0, 2);
    imap.insert(20, 4);
    imap.insert(-3, 3);
    let sorted_keys: Vec<i64> = imap.keys().copied().collect::<Vec<i64>>();
    let vsum = sum_btree_values(&imap);
    let weighted: i64 = imap.iter().enumerate().map(|(i, (&k, &v))| (i as i64 + 1) * (k + v)).sum::<i64>();

    println!(
        "bmap: p0={} p1={} gd={} gm={} rc={} rm={} kv=[{}] rkeys=[{}]",
        prev_none.is_none(),
        prev_some.unwrap_or(-1),
        got_date,
        got_miss,
        rem_cherry,
        rem_miss,
        kv_out,
        rev_keys
    );
    println!(
        "imap: keys=[{},{},{},{},{}] vsum={} w={} has0={} has9={}",
        sorted_keys[0],
        sorted_keys[1],
        sorted_keys[2],
        sorted_keys[3],
        sorted_keys[4],
        vsum,
        weighted,
        imap.contains_key(&0),
        imap.contains_key(&9)
    );
}

fn test_btreeset() {
    let mut s: BTreeSet<i64> = BTreeSet::new();
    let i1 = s.insert(30);
    let i2 = s.insert(10);
    let i3 = s.insert(20);
    let i4 = s.insert(10); // duplicate -> false
    s.insert(5);
    s.insert(40);
    let r1 = s.remove(&20);
    let r2 = s.remove(&99);
    let fst = *s.first().unwrap();
    let lst = *s.last().unwrap();
    let rev_all: Vec<i64> = s.iter().rev().copied().collect::<Vec<i64>>();
    let pf = s.pop_first().unwrap();
    let pl = s.pop_last().unwrap();

    // Lexicographical `&str` BTreeSet
    let mut ws: BTreeSet<&str> = BTreeSet::new();
    ws.insert("zebra");
    ws.insert("alpha");
    ws.insert("middle");
    ws.insert("alpha");
    let mut w_joined = String::new();
    for &w in ws.iter() {
        if !w_joined.is_empty() {
            w_joined.push('/');
        }
        w_joined.push_str(w);
    }

    println!(
        "bset: ins=({},{},{},{}) rem=({},{}) fl=({},{}) rev=[{},{},{},{}] pop=({},{}) rem_len={} ws={}",
        i1,
        i2,
        i3,
        i4,
        r1,
        r2,
        fst,
        lst,
        rev_all[0],
        rev_all[1],
        rev_all[2],
        rev_all[3],
        pf,
        pl,
        s.len(),
        w_joined
    );
}

fn test_flatmap_flatten_retain() {
    // 1. `.flat_map()` with range & early `.take()` (nested break label!)
    let tri_sum: i64 = (1i64..=4).flat_map(|n| 1i64..=n).sum::<i64>();
    // (1) + (1+2) + (1+2+3) + (1+2+3+4) = 1 + 3 + 6 + 10 = 20
    let take5: Vec<i64> = (1i64..=5).flat_map(|n| 1i64..=n).take(5).collect::<Vec<i64>>();
    // [1, 1, 2, 1, 2]

    // 2. `.flat_map()` over strings -> words -> chars!
    let lines: [&str; 2] = ["hi rust", "gpu fast"];
    let word_cnt = lines.iter().flat_map(|s| s.split_whitespace()).count();
    let non_space = lines.iter().flat_map(|s| s.chars()).filter(|&c| c != ' ').count();

    // 3. `.flatten()` on 2D array, `.chunks()`, and `Option` stream
    let grid: [[i64; 3]; 2] = [[1, 2, 3], [4, 5, 6]];
    let grid_sum: i64 = grid.iter().flatten().copied().sum::<i64>();
    let raw: [i64; 6] = [10, 20, 30, 40, 50, 60];
    let chunk_flat_sum: i64 = raw.chunks(2).flatten().copied().skip(1).take(4).sum::<i64>();
    // 20 + 30 + 40 + 50 = 140
    let opt_flat_sum: i64 = (1i64..=6).map(|x| if x % 2 == 0 { Some(x * 10) } else { None }).flatten().sum::<i64>();
    // 20 + 40 + 60 = 120

    // 4. `Vec::retain(|&x| ...)` and `Vec::retain(|x| ...)` in-place compaction
    let mut nums: Vec<i64> = vec![3, 12, 7, 24, 5, 18, 2, 30];
    nums.retain(|&x| x % 2 == 0);
    let after_even = nums.len();
    nums.retain(|x| *x > 15);
    // [24, 18, 30]

    println!(
        "fmap: tri={} t5=[{},{},{},{},{}] wc={} ns={} gsum={} cf={} of={} ret=({}:[{},{},{}])",
        tri_sum,
        take5[0],
        take5[1],
        take5[2],
        take5[3],
        take5[4],
        word_cnt,
        non_space,
        grid_sum,
        chunk_flat_sum,
        opt_flat_sum,
        after_even,
        nums[0],
        nums[1],
        nums[2]
    );
}

fn test_str_case_and_split_once() {
    let raw = "Hello, Eris-GPU 2026! [Rust_99] 🦀";
    let lo = raw.to_lowercase();
    let up = lo.to_uppercase();
    let alo = "ÉRIS_CPU".to_ascii_lowercase();
    let aup = alo.to_ascii_uppercase();

    let kv = "host=localhost=8080";
    let (k1, v1) = match kv.split_once('=') {
        Some((a, b)) => (a, b),
        None => ("", ""),
    };
    let (k2, v2) = match kv.rsplit_once('=') {
        Some((a, b)) => (a, b),
        None => ("", ""),
    };
    let path = "std::collections::BTreeMap";
    let (p1, p2) = match path.split_once("::") {
        Some((a, b)) => (a, b),
        None => ("", ""),
    };
    let (r1, r2) = match path.rsplit_once("::") {
        Some((a, b)) => (a, b),
        None => ("", ""),
    };
    let none_hit = path.split_once("->").is_none();
    let (e1, e2) = match "abc".split_once("") {
        Some((a, b)) => (a, b),
        None => ("?", "?"),
    };
    let (re1, re2) = match "abc".rsplit_once("") {
        Some((a, b)) => (a, b),
        None => ("?", "?"),
    };

    println!("str1: lo=[{}] up=[{}] alo=[{}] aup=[{}]", lo, up, alo, aup);
    println!(
        "str2: s1=({}|{}) rs1=({}|{}) p=({}|{}) rp=({}|{}) none={} emp=({}|{}|{}|{})",
        k1, v1, k2, v2, p1, p2, r1, r2, none_hit, e1, e2, re1, re2
    );
}

fn main() {
    test_btreemap();
    test_btreeset();
    test_flatmap_flatten_retain();
    test_str_case_and_split_once();
}
