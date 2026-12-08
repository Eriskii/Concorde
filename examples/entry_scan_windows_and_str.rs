//! Showcase #31 (Milestone 30): Real-Rust HashMap/BTreeMap `.entry()` API,
//! stateful & predicate iterator combinators (`.scan`, `.take_while`, `.skip_while`,
//! `.inspect`, `.min_by_key`, `.max_by_key`), `.windows()`/`.chunks_exact()` pipelines,
//! UTF-8 `str::char_indices()` (forward & `.rev()`), `str::rsplit()`, and `str::trim*_matches()`.

use std::collections::{BTreeMap, HashMap};

#[derive(Default)]
struct Stats {
    count: i64,
    total: i64,
}

fn bump_map(m: &mut HashMap<i64, i64>, k: i64, delta: i64) {
    *m.entry(k).or_default() += delta;
}

fn main() {
    // 1. HashMap & BTreeMap .entry() API: or_insert, and_modify, or_insert_with, or_insert_with_key, or_default
    let mut freq: HashMap<&str, i64> = HashMap::new();
    let mut bfreq: BTreeMap<&str, i64> = BTreeMap::new();
    for w in "rust gpu rust metal rust gpu zig".split_whitespace() {
        *freq.entry(w).or_insert(0) += 1;
        *bfreq.entry(w).or_default() += 1;
    }
    println!(
        "freq: rust={} gpu={} metal={} zig={}",
        freq.get(&"rust").copied().unwrap_or(0),
        freq.get(&"gpu").copied().unwrap_or(0),
        freq.get(&"metal").copied().unwrap_or(0),
        freq.get(&"zig").copied().unwrap_or(0)
    );
    let mut bsum: i64 = 0;
    for (k, v) in bfreq.iter() {
        println!("bfreq {}={}", *k, *v);
        bsum += *v;
    }
    println!("bsum={}", bsum);

    // Chained and_modify + eager or_insert vs lazy or_insert_with + or_insert_with_key
    let mut m: HashMap<&str, i64> = HashMap::new();
    let mut eager_calls: i64 = 0;
    let mut lazy_calls: i64 = 0;
    m.entry("a").and_modify(|v| *v += 100).or_insert({
        eager_calls += 1;
        5
    });
    m.entry("a").and_modify(|v| *v *= 2).and_modify(|v| *v += 3).or_insert({
        eager_calls += 1;
        99
    });
    m.entry("a").or_insert_with(|| {
        lazy_calls += 1;
        77
    });
    m.entry("b").or_insert_with(|| {
        lazy_calls += 1;
        77
    });
    m.entry("hello").or_insert_with_key(|k| (k.len() as i64) * 10);
    m.entry("hello").and_modify(|v| *v += 7).or_insert_with_key(|k| (k.len() as i64) * 100);
    println!(
        "entry_mod: a={} b={} hello={} eager={} lazy={}",
        m.get(&"a").copied().unwrap_or(0),
        m.get(&"b").copied().unwrap_or(0),
        m.get(&"hello").copied().unwrap_or(0),
        eager_calls,
        lazy_calls
    );

    // Grouping into HashMap<&str, Vec<i64>> with .or_default().push(x) + BTreeMap<i64, Stats> + &mut HashMap helper
    let mut groups: HashMap<&str, Vec<i64>> = HashMap::new();
    for (tag, val) in [("odd", 1i64), ("even", 2), ("odd", 3), ("even", 4), ("odd", 5)] {
        groups.entry(tag).or_default().push(val);
    }
    let odd_sum: i64 = groups.get(&"odd").unwrap().iter().copied().sum();
    let even_sum: i64 = groups.get(&"even").unwrap().iter().copied().sum();
    println!("groups: odd={} even={}", odd_sum, even_sum);

    let mut stats: BTreeMap<i64, Stats> = BTreeMap::new();
    for x in [10i64, 15, 22, 27, 13] {
        let bucket = x / 10;
        let st = stats.entry(bucket).or_default();
        st.count += 1;
        st.total += x;
    }
    for (bk, st) in stats.iter() {
        println!("bucket {} cnt={} tot={}", *bk, st.count, st.total);
    }

    let mut im: HashMap<i64, i64> = HashMap::new();
    bump_map(&mut im, 7, 3);
    bump_map(&mut im, 7, 4);
    bump_map(&mut im, 9, 10);
    println!("bump: 7={} 9={}", im.get(&7).copied().unwrap_or(0), im.get(&9).copied().unwrap_or(0));

    // 2. Iterator combinators: take_while, skip_while, inspect, scan, min_by_key, max_by_key
    let nums = [1i64, 3, 5, 2, 8, 12, 4, 20];
    let mut insp_cnt: i64 = 0;
    let mut insp_sum: i64 = 0;
    let pipe: Vec<i64> = nums
        .iter()
        .copied()
        .skip_while(|&x| x < 5)
        .inspect(|&x| {
            insp_cnt += 1;
            insp_sum += x;
        })
        .take_while(|&x| x < 12)
        .collect();
    println!(
        "sw_tw: len={} [0]={} [1]={} [2]={} insp_cnt={} insp_sum={}",
        pipe.len(),
        pipe[0],
        pipe[1],
        pipe[2],
        insp_cnt,
        insp_sum
    );

    // Stateful .scan() with early None stop
    let running: Vec<i64> = [3i64, 4, 5, 6, 7]
        .iter()
        .copied()
        .scan(0i64, |acc, x| {
            *acc += x;
            if *acc > 15 { None } else { Some(*acc) }
        })
        .collect();
    println!("scan: len={} vals={},{},{}", running.len(), running[0], running[1], running[2]);

    // Tie-breaking min_by_key (first min) vs max_by_key (last max) + string len + empty None
    let pairs = [(1i64, 10i64), (2, 5), (3, 5), (4, 10)];
    let min_p: Option<(i64, i64)> = pairs.iter().copied().min_by_key(|p| p.1);
    let max_p: Option<(i64, i64)> = pairs.iter().copied().max_by_key(|p| p.1);
    let empty_arr: [i64; 0] = [];
    let empty_min: Option<i64> = empty_arr.iter().copied().min_by_key(|&x| x);
    let longest = "hi,rust,ok,fast,a".split(',').max_by_key(|w| w.len()).unwrap_or("");
    let shortest = "hi,rust,ok,fast,a".split(',').min_by_key(|w| w.len()).unwrap_or("");
    let (m1, m2) = min_p.unwrap();
    let (x1, x2) = max_p.unwrap();
    println!(
        "by_key: min=({},{}) max=({},{}) empty={} long={} short={}",
        m1,
        m2,
        x1,
        x2,
        empty_min.is_none(),
        longest,
        shortest
    );

    // 3. Slice .windows() & .chunks_exact() functional iterator chains
    let sorted = [1i64, 2, 2, 5, 9];
    let unsorted = [1i64, 4, 3, 5];
    let is_s1 = sorted.windows(2).all(|w| w[0] <= w[1]);
    let is_s2 = unsorted.windows(2).all(|w| w[0] <= w[1]);
    let max_w3 = sorted.windows(3).map(|w| w[0] + w[1] + w[2]).max().unwrap_or(0);
    let chunks_v: Vec<i64> = [1i64, 2, 3, 4, 5, 6, 7].chunks_exact(3).map(|c| c[0] * 100 + c[1] * 10 + c[2]).collect();
    println!("win_chk: s1={} s2={} max_w3={} chunks=({},{})", is_s1, is_s2, max_w3, chunks_v[0], chunks_v[1]);

    // 4. UTF-8 char_indices() (forward & .rev()), rsplit(), and trim*_matches()
    let utf8 = "aé€🦀!";
    let mut fwd_off: i64 = 0;
    for (idx, ch) in utf8.char_indices() {
        fwd_off = fwd_off * 100 + (idx as i64);
        if !ch.is_ascii() {
            println!("ci_non_ascii {}={}", idx, ch);
        }
    }
    let rev_offs: Vec<i64> = utf8.char_indices().rev().map(|(i, _)| i as i64).collect();
    println!(
        "ci_rev: fwd={} rev={},{},{},{},{}",
        fwd_off, rev_offs[0], rev_offs[1], rev_offs[2], rev_offs[3], rev_offs[4]
    );

    let rparts: Vec<&str> = "alpha,beta,,gamma,".rsplit(',').collect();
    let r2: Vec<&str> = "a::b::c::d".rsplit("::").take(2).collect();
    let rempty = "".rsplit(',').count();
    println!(
        "rsplit: n={} [0]='{}' [1]='{}' [2]='{}' [3]='{}' [4]='{}' r2=({},{}) empty={}",
        rparts.len(),
        rparts[0],
        rparts[1],
        rparts[2],
        rparts[3],
        rparts[4],
        r2[0],
        r2[1],
        rempty
    );

    let t_ch = "///foo/bar///".trim_matches('/');
    let t_all = "///".trim_matches('/');
    let t_s = "0004200".trim_start_matches('0');
    let t_e = "0004200".trim_end_matches('0');
    let t_str = "ababxyab".trim_start_matches("ab").trim_end_matches("ab");
    let t_pre = "0x0xFF".trim_start_matches("0x");
    let t_nop = "abc".trim_start_matches("");
    let t_cl = "__123hello456!!".trim_matches(|c: char| !c.is_alphabetic());
    let t_utf = "ééhi€€".trim_matches(|c: char| !c.is_ascii());
    let t_split: Vec<&str> = "///a/b/c///".trim_matches('/').split('/').collect();
    println!(
        "trim: ch='{}' all='{}' s='{}' e='{}' str='{}' pre='{}' nop='{}' cl='{}' utf='{}' sp={}",
        t_ch,
        t_all,
        t_s,
        t_e,
        t_str,
        t_pre,
        t_nop,
        t_cl,
        t_utf,
        t_split.len()
    );
}
