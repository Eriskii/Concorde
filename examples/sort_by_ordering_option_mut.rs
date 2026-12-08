// Showcase #32 (Milestone 32):
// - `std::cmp::Ordering` (`Less`, `Equal`, `Greater`, `.reverse()`, `.then()`, `.then_with()`, `.is_*()`)
// - `.cmp(&other)` on ints, unsigned ints, `char`, `bool`, `&str`, `String` (borrow-safe!), tuples
// - Lexicographical `<`/`<=`/`>`/`>=` on `&str`, `String`, slices, `Vec`, and tuples
// - Stable in-place `Vec`/`slice` `.sort_by(|a, b| ...)` & `.sort_by_key(|x| ...)` (multi-key structs & sub-slices)
// - `Option::{take, replace, get_or_insert, get_or_insert_with, as_mut}` + `Result::as_mut`
// - Iterator & String completeness: `.rfind()`, `.rposition()`, `.find_map()`, `.splitn()`, `.rsplitn()`

use std::cmp::Ordering;
use std::cmp::Ordering::{Equal, Greater, Less};

struct Record {
    dept: &'static str,
    score: i64,
    id: i64,
}

fn ord_code(o: Ordering) -> i64 {
    match o {
        Less => -1,
        Equal => 0,
        Greater => 1,
    }
}

fn test_ordering_and_lex_cmp() {
    let mut lazy_hits: i64 = 0;
    let o1 = 10i64.cmp(&20).then_with(|| {
        lazy_hits += 1;
        20i64.cmp(&10)
    });
    let o2 = 10i64.cmp(&10).then_with(|| {
        lazy_hits += 1;
        20i64.cmp(&10)
    });
    let o3 = o2.reverse();
    let o4 = Equal.then(Less);
    println!(
        "ord: {} {} {} {} lazy={} flags={}{}{}{}{}{}",
        ord_code(o1),
        ord_code(o2),
        ord_code(o3),
        ord_code(o4),
        lazy_hits,
        if o1.is_lt() { 1 } else { 0 },
        if o1.is_le() { 1 } else { 0 },
        if o2.is_gt() { 1 } else { 0 },
        if o2.is_ge() { 1 } else { 0 },
        if Equal.is_eq() { 1 } else { 0 },
        if Greater.is_ne() { 1 } else { 0 }
    );

    // Borrow-safe String `.cmp(&other)` + lexicographical `<`/`<=`/`>`/`>=` on strings, slices, tuples
    let s1 = String::from("alpha");
    let s2 = String::from("alpine");
    let sc = s1.cmp(&s2);
    let kept = s1.len() + s2.len();
    let a = [1i64, 2, 3];
    let b = [1i64, 2, 4];
    let t1 = (2i64, "ab");
    let t2 = (2i64, "ac");
    let t3 = (2i64, "ab");
    println!(
        "lex: {} kept={} str={} arr={} tup={}{}{} ch={} u={}",
        ord_code(sc),
        kept,
        if "ab" < "abc" && "b" > "aa" && "xy" <= "xy" { 1 } else { 0 },
        if a < b && a <= a && b > a { 1 } else { 0 },
        if t1 < t2 { 1 } else { 0 },
        if t1 <= t3 { 1 } else { 0 },
        if t2 > t1 { 1 } else { 0 },
        ord_code('a'.cmp(&'z')),
        ord_code(5u64.cmp(&5u64))
    );
}

fn test_stable_sort_by_and_key() {
    // 1. Stability check with equal keys (`abs()`)
    let mut nums: Vec<i64> = vec![-3, 1, 3, -1, 0, -2, 2, -3];
    nums.sort_by_key(|&x| x.abs());
    print!("abs:");
    for &x in nums.iter() {
        print!(" {}", x);
    }
    println!("");

    // 2. Sub-slice descending `sort_by` leaving endpoints untouched
    let mut sub: Vec<i64> = vec![99, 3, 1, 4, 1, 5, 88];
    sub[1..6].sort_by(|a, b| b.cmp(a));
    print!("sub:");
    for &x in sub.iter() {
        print!(" {}", x);
    }
    println!("");

    // 3. Multi-key struct `sort_by` (score desc, dept asc) preserving insertion `id` order on ties!
    let mut recs: Vec<Record> = vec![
        Record { dept: "eng", score: 90, id: 1 },
        Record { dept: "ops", score: 95, id: 2 },
        Record { dept: "eng", score: 90, id: 3 },
        Record { dept: "art", score: 90, id: 4 },
        Record { dept: "ops", score: 80, id: 5 },
        Record { dept: "art", score: 90, id: 6 },
    ];
    recs.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.dept.cmp(&b.dept)));
    print!("by:");
    for r in recs.iter() {
        print!(" {}:{}:{}", r.dept, r.score, r.id);
    }
    println!("");

    // 4. Multi-key tuple `sort_by_key` (`(dept asc, -score asc)`) preserving tie `id` stability!
    recs.sort_by_key(|r| (r.dept, -r.score));
    print!("key:");
    for r in recs.iter() {
        print!(" {}:{}:{}", r.dept, r.score, r.id);
    }
    println!("");

    // 5. String length then lex sort
    let mut words: Vec<&str> = vec!["pear", "fig", "plum", "kiwi", "a", "bee", "ant"];
    words.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
    print!("words:");
    for &w in words.iter() {
        print!(" {}", w);
    }
    println!("");
}

fn test_option_mut_and_as_mut() {
    let mut opt: Option<i64> = Some(42);
    let taken1 = opt.take().map(|x| x * 3).unwrap_or(-1);
    let taken2 = opt.take().unwrap_or(-1);
    let rep1 = opt.replace(10).unwrap_or(-1);
    let rep2 = opt.replace(25).unwrap_or(-1);
    let after_rep = opt.unwrap_or(-1);
    println!("opt_tr: {} {} {} {} {}", taken1, taken2, rep1, rep2, after_rep);

    let mut slot: Option<i64> = None;
    *slot.get_or_insert(10) += 7;
    let keep = *slot.get_or_insert(999);
    if let Some(v) = slot.as_mut() {
        *v *= 2;
    }

    let mut lazy_cnt: i64 = 0;
    let mut text: Option<String> = None;
    let sref = text.get_or_insert_with(|| {
        lazy_cnt += 1;
        String::from("eris")
    });
    sref.push_str("_gpu");
    let sref2 = text.get_or_insert_with(|| {
        lazy_cnt += 1;
        String::from("never")
    });
    sref2.push('!');

    let mut res: Result<i64, i64> = Ok(15);
    if let Ok(v) = res.as_mut() {
        *v += 5;
    }
    let mut rerr: Result<i64, i64> = Err(7);
    if let Err(e) = rerr.as_mut() {
        *e *= 3;
    }
    println!(
        "opt_ins: slot={} keep={} lazy={} txt={} ok={} err={}",
        slot.unwrap_or(0),
        keep,
        lazy_cnt,
        text.unwrap(),
        res.unwrap_or(0),
        rerr.err().unwrap_or(0)
    );
}

fn test_iter_and_splitn() {
    let data = [10i64, 20, 30, 20, 40, 25];
    let mut rfind_checks: i64 = 0;
    let rf1 = data
        .iter()
        .rfind(|&&x| {
            rfind_checks += 1;
            x % 20 == 0
        })
        .copied()
        .unwrap_or(-1);
    let rf2 = data.iter().copied().filter(|&x| x < 35).rfind(|&x| x % 10 == 0).unwrap_or(-1);
    let rp1 = data.iter().rposition(|&x| x == 20).unwrap_or(99);
    let rp2 = data.iter().rposition(|&x| x == 77).unwrap_or(99);
    let rp_ch = "abacaba".bytes().rposition(|b| b == b'b').unwrap_or(99);

    let tokens = ["nope", "bad", "42", "99"];
    let mut fm_checks: i64 = 0;
    let fm1 = tokens
        .iter()
        .find_map(|&s| {
            fm_checks += 1;
            s.parse::<i64>().ok()
        })
        .unwrap_or(-1);
    let fm2 = ["x", "y"].iter().find_map(|&s| s.parse::<i64>().ok()).unwrap_or(-1);
    println!(
        "iter: rf1={} chk={} rf2={} rp={} {} {} fm={} fm_chk={} fm2={}",
        rf1, rfind_checks, rf2, rp1, rp2, rp_ch, fm1, fm_checks, fm2
    );

    let csv = "a,b,c,d";
    let s0: Vec<&str> = csv.splitn(0, ",").collect();
    let s1: Vec<&str> = csv.splitn(1, ',').collect();
    let s2: Vec<&str> = csv.splitn(2, ",").collect();
    let s5: Vec<&str> = csv.splitn(5, ',').collect();
    let r2: Vec<&str> = csv.rsplitn(2, ',').collect();
    let r0: Vec<&str> = csv.rsplitn(0, ",").collect();
    let emp: Vec<&str> = "".splitn(2, ",").collect();
    print!(
        "sn: n0={} n1={} n2=[{}|{}] n5={} r2=[{}|{}] r0={} emp={}",
        s0.len(),
        s1.len(),
        s2[0],
        s2[1],
        s5.len(),
        r2[0],
        r2[1],
        r0.len(),
        emp.len()
    );
    let mut path_parts: usize = 0;
    for part in "std::cmp::Ordering::Less".rsplitn(3, "::") {
        print!(" <{}>", part);
        path_parts += 1;
    }
    println!(" cnt={}", path_parts);
}

fn main() {
    test_ordering_and_lex_cmp();
    test_stable_sort_by_and_key();
    test_option_mut_and_as_mut();
    test_iter_and_splitn();
}
