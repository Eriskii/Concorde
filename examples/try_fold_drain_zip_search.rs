//! Showcase #33 (Milestone 34):
//! `Iterator::try_fold` & `try_for_each` (`Option` & `Result` short-circuiting),
//! `Option::{zip, flatten, unwrap_or_default, is_some_and}` & `Result::{unwrap_or_default, is_ok_and, is_err_and}`,
//! `Vec::{drain, resize_with, dedup_by, dedup_by_key}`, `slice::{binary_search_by, binary_search_by_key}`,
//! `slice::{rchunks, rchunks_exact, split(|&x| pred)}`.

#[derive(Copy, Clone, Default)]
struct Item {
    id: i64,
    score: i64,
}

#[derive(Copy, Clone)]
struct Named {
    name: &'static str,
    val: i64,
}

fn print_i64_slice(s: &[i64]) {
    print!("[");
    for (i, &x) in s.iter().enumerate() {
        if i > 0 {
            print!(",");
        }
        print!("{}", x);
    }
    print!("]");
}

fn print_usize_slice(s: &[usize]) {
    print!("[");
    for (i, &x) in s.iter().enumerate() {
        if i > 0 {
            print!(",");
        }
        print!("{}", x);
    }
    print!("]");
}

fn test_try_fold_and_for_each() {
    let nums: Vec<i64> = vec![10, 20, 30, 40];
    let ok_sum: Option<i64> =
        nums.iter().copied().try_fold(0i64, |acc, x| if acc + x <= 200 { Some(acc + x) } else { None });
    let mut visited: usize = 0;
    let ab_sum: Option<i64> = nums.iter().copied().try_fold(0i64, |acc, x| {
        visited += 1;
        if acc + x <= 50 { Some(acc + x) } else { None }
    });
    println!("tf_opt:{} none:{} vis:{}", ok_sum.unwrap_or(-1), ab_sum.is_none(), visited);

    let vals = [4i64, 8, -3, 12];
    let mut rvis: usize = 0;
    let r_err: Result<i64, &str> = vals.iter().copied().try_fold(0i64, |acc, x| {
        rvis += 1;
        if x < 0 { Err("neg") } else { Ok(acc + x) }
    });
    let r_ok: Result<i64, &str> = [1i64, 2, 3, 4].iter().copied().try_fold(1i64, |acc, x| Ok(acc * x));
    println!("tf_res:{} err:{} rvis:{}", r_ok.unwrap_or(-1), r_err.unwrap_err(), rvis);

    // Non-Copy String accumulator in try_fold (Polonius move-safety!)
    let words = ["go", "rust", "stop", "never"];
    let built: Result<String, &str> = words.iter().copied().try_fold(String::new(), |mut acc, w| {
        if w == "stop" {
            Err("halted")
        } else {
            if !acc.is_empty() {
                acc.push('-');
            }
            acc.push_str(w);
            Ok(acc)
        }
    });
    let full: Result<String, &str> = ["a", "b", "c"].iter().copied().try_fold(String::new(), |mut acc, w| {
        acc.push_str(w);
        Ok(acc)
    });
    println!("tf_str:{} full:{}", built.unwrap_err(), full.unwrap());

    // try_for_each with Option<()> and Result<(), &str>
    let mut acc_fe: i64 = 0;
    let fe_opt: Option<()> = [2i64, 4, 5, 8].iter().copied().try_for_each(|x| {
        if x % 2 != 0 {
            None
        } else {
            acc_fe += x;
            Some(())
        }
    });
    let mut acc_re: i64 = 0;
    let fe_res: Result<(), &str> = [1i64, 3, 7, 10].iter().copied().try_for_each(|x| {
        if x > 8 {
            Err("big")
        } else {
            acc_re += x;
            Ok(())
        }
    });
    println!("tfe:opt_none={} acc={} res_err={} acc2={}", fe_opt.is_none(), acc_fe, fe_res.unwrap_err(), acc_re);
}

fn test_option_result_combinators() {
    let a1: Option<i64> = Some(7);
    let b1: Option<i64> = Some(5);
    let a2: Option<i64> = Some(7);
    let n2: Option<i64> = None;
    let n3: Option<i64> = None;
    let b3: Option<i64> = Some(5);
    let z1 = a1.zip(b1).map(|(x, y)| x * 10 + y);
    let z2 = a2.zip(n2);
    let z3 = n3.zip(b3);
    println!("zip:{} {} {}", z1.unwrap_or(-1), z2.is_none(), z3.is_none());

    let nested_ok: Option<Option<i64>> = Some(Some(42));
    let nested_in: Option<Option<i64>> = Some(None);
    let nested_out: Option<Option<i64>> = None;
    println!(
        "flat:{} {} {}",
        nested_ok.flatten().unwrap_or(-1),
        nested_in.flatten().is_none(),
        nested_out.flatten().is_none()
    );

    let o_none: Option<i64> = None;
    let o_str: Option<String> = None;
    let o_item: Option<Item> = None;
    let r_err: Result<i64, &str> = Err("bad");
    let r_ok: Result<i64, &str> = Ok(99);
    let def_it: Item = o_item.unwrap_or_default();
    println!(
        "uod:{} '{}' {}:{} {} {}",
        o_none.unwrap_or_default(),
        o_str.unwrap_or_default(),
        def_it.id,
        def_it.score,
        r_err.unwrap_or_default(),
        r_ok.unwrap_or_default()
    );

    let s_opt: Option<String> = Some(String::from("hello"));
    let ok_s = s_opt.as_ref().is_some_and(|s| s.len() == 5);
    let no_s = s_opt.as_ref().is_some_and(|s| s.len() == 3);
    let n4: Option<i64> = None;
    let r1: Result<i64, &str> = Ok(24);
    let r2: Result<i64, &str> = Err("boom");
    let r3: Result<i64, &str> = Err("boom");
    println!(
        "isa:{} {} {} {} {} {} keep={}",
        ok_s,
        no_s,
        n4.is_some_and(|x| x > 0),
        r1.is_ok_and(|x| x == 24),
        r2.is_ok_and(|x| x == 24),
        r3.is_err_and(|e| e == "boom"),
        s_opt.unwrap()
    );
}

fn test_vec_drain_resize_dedup() {
    let mut v: Vec<i64> = vec![10, 20, 30, 40, 50, 60];
    let mid: Vec<i64> = v.drain(1..4).collect();
    let tail_rev: i64 = v.drain(1..).rev().fold(0i64, |acc, x| acc * 100 + x);
    print!("drain1:mid=");
    print_i64_slice(mid.as_slice());
    print!(" tail_rev={} rem=", tail_rev);
    print_i64_slice(v.as_slice());
    println!("");

    let mut v2: Vec<i64> = vec![1, 2, 3, 4, 5];
    let mut front_sum: i64 = 0;
    for x in v2.drain(..2) {
        front_sum += x;
    }
    v2.drain(1..=2);
    print!("drain2:fsum={} rem=", front_sum);
    print_i64_slice(v2.as_slice());
    println!("");

    // Non-Copy Vec<String> drain(..)
    let mut vs: Vec<String> = vec![String::from("x"), String::from("y"), String::from("z")];
    let drained_s: Vec<String> = vs.drain(..).collect();
    println!("drain_s:rem={} got={}-{}-{}", vs.len(), drained_s[0], drained_s[1], drained_s[2]);

    // resize_with (grow with stateful closure, shrink without calling closure)
    let mut rvec: Vec<i64> = vec![100];
    let mut seq: i64 = 0;
    rvec.resize_with(5, || {
        seq += 3;
        seq
    });
    let after_grow = rvec.clone();
    rvec.resize_with(2, || {
        seq += 999;
        seq
    });
    print!("rw:grow=");
    print_i64_slice(after_grow.as_slice());
    print!(" shrink=");
    print_i64_slice(rvec.as_slice());
    println!(" seq={}", seq);

    // dedup_by (mutating previous kept element!) & dedup_by_key
    let mut runs: Vec<i64> = vec![2, 2, 2, 5, 1, 1, 7];
    runs.dedup_by(|a, b| {
        if *a == *b || (*a == 2 && *b % 2 == 0) {
            *b += *a;
            true
        } else {
            false
        }
    });
    let mut items: Vec<Item> = vec![
        Item { id: 1, score: 10 },
        Item { id: 1, score: 20 },
        Item { id: 2, score: 30 },
        Item { id: 3, score: 40 },
        Item { id: 3, score: 50 },
        Item { id: 1, score: 60 },
    ];
    items.dedup_by_key(|it| it.id);
    print!("dedup:runs=");
    print_i64_slice(runs.as_slice());
    print!(" keys=");
    for it in items.iter() {
        print!("{}:{} ", it.id, it.score);
    }
    println!("");
}

fn test_binary_search_and_slice_iters() {
    let table: Vec<Named> = vec![
        Named { name: "alice", val: 10 },
        Named { name: "bob", val: 25 },
        Named { name: "carol", val: 40 },
        Named { name: "dave", val: 55 },
        Named { name: "eve", val: 70 },
    ];
    let b1 = table.binary_search_by_key(&40i64, |n| n.val);
    let b2 = table.binary_search_by_key(&30i64, |n| n.val);
    let b3 = table.binary_search_by_key(&"dave", |n| n.name);
    let b4 = table.binary_search_by_key(&"aaa", |n| n.name);
    let b5 = table.binary_search_by(|n| n.val.cmp(&70));
    let b6 = table.binary_search_by(|n| n.val.cmp(&99));
    let hit4 = table.binary_search_by_key(&"eve", |n| n.name).is_ok_and(|i| i == 4);
    println!(
        "bs:ok={} err={} ok_s={} err_s={} by={} by_e={} hit4={}",
        b1.unwrap(),
        b2.unwrap_err(),
        b3.unwrap(),
        b4.unwrap_err(),
        b5.unwrap(),
        b6.unwrap_err(),
        hit4
    );

    // rchunks & rchunks_exact
    let data = [1i64, 2, 3, 4, 5];
    let rc_sums: Vec<i64> = data.rchunks(2).map(|c| c.iter().copied().sum::<i64>()).collect();
    let rce_sums: Vec<i64> = data.rchunks_exact(2).map(|c| c.iter().copied().sum::<i64>()).collect();
    let mut rc3_lens: Vec<usize> = Vec::new();
    for ch in data.rchunks(3) {
        rc3_lens.push(ch.len());
    }
    print!("rchunks:rc=");
    print_i64_slice(rc_sums.as_slice());
    print!(" rce=");
    print_i64_slice(rce_sums.as_slice());
    print!(" rc3=");
    print_usize_slice(rc3_lens.as_slice());
    println!("");

    // slice::split(|&x| pred) across interior, leading/trailing, single-delim, and empty slices!
    let s1 = [1i64, 0, 2, 3, 0, 4];
    let g1: Vec<i64> = s1.split(|&x| x == 0).map(|g| g.iter().copied().sum::<i64>()).collect();
    let s2 = [0i64, 9, 0];
    let g2: Vec<usize> = s2.split(|&x| x == 0).map(|g| g.len()).collect();
    let s3 = [0i64];
    let g3 = s3.split(|&x| x == 0).count();
    let empty: [i64; 0] = [];
    let g4 = empty.split(|&x| x == 0).count();
    print!("ssplit:g1=");
    print_i64_slice(g1.as_slice());
    print!(" g2=");
    print_usize_slice(g2.as_slice());
    println!(" g3={} g4={}", g3, g4);
}

fn main() {
    test_try_fold_and_for_each();
    test_option_result_combinators();
    test_vec_drain_resize_dedup();
    test_binary_search_and_slice_iters();
}
