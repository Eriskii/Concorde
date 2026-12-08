// Milestone 38 Showcase #35: Modern Rust `let ... else` (RFC 3137), slice ergonomics
// (`join`, `concat`, `copy_from_slice`, `clone_from_slice`, `partition_point`, `split_first`,
// `split_last`), `str::{replacen, find(|c| ...), rfind(|c| ...), split_terminator, rsplit_terminator}`,
// `std::iter::{once, repeat, empty, successors, from_fn}`, and `VecDeque`/`BinaryHeap` completeness!

use std::collections::{BinaryHeap, VecDeque};
use std::iter::{self, empty, from_fn, once, repeat, successors};

#[derive(Copy, Clone)]
enum Packet {
    Data(i64, i64),
    Empty,
}

fn parse_pair_let_else(s: &str) -> i64 {
    let Some(colon) = s.find(|c| c == ':') else {
        return -1;
    };
    let lhs = &s[0..colon];
    let rhs = &s[colon + 1..s.len()];
    let Ok(mut a) = lhs.parse::<i64>() else {
        return -2;
    };
    let Ok(b) = rhs.parse::<i64>() else {
        return -3;
    };
    a += b * 10;
    a
}

fn test_let_else() {
    println!("le1={} {} {}", parse_pair_let_else("7:4"), parse_pair_let_else("nope"), parse_pair_let_else("7:bad"));

    // Multi-binding `let ... else` with `mut` and custom enum + `if/else` inside RHS
    let pkts = [Packet::Data(3, 5), Packet::Empty, Packet::Data(10, 2)];
    let mut total: i64 = 0;
    for &p in pkts.iter() {
        let Packet::Data(mut x, y) = p else {
            total += 100;
            continue;
        };
        x *= 2;
        total += x + y;
    }

    // `let ... else` with parenthesized `if ... else` inside RHS and zero-binding `Some(_)`
    let flag = true;
    let Some(v) = (if flag { Some(42i64) } else { None }) else {
        return;
    };
    let Some(_) = Some(1i64) else { panic!("unreachable") };

    // Chained `split_first` + `let ... else` + slice method on destructured tail!
    let nums = [10i64, 20, 30, 40];
    let Some((head, tail)) = nums.split_first() else {
        return;
    };
    let tail_ok = tail.starts_with(&[20i64, 30]);
    println!("le2={} {} {} {} {}", total, v, *head, tail.len(), tail_ok);
}

fn test_slice_ergonomics() {
    // `join` & `concat` on `&[&str]`, `[&str; N]`, and `Vec<String>`
    let parts = ["rust", "on", "metal"];
    let joined = parts.join("-");
    let cat = parts.concat();
    let empty_parts: [&str; 0] = [];
    let empty_j = empty_parts.join(",");

    let mut owned: Vec<String> = Vec::new();
    owned.push(String::from("alpha"));
    owned.push(String::from("beta"));
    owned.push(String::from("gamma"));
    let owned_j = owned.join("::");
    let owned_c = owned.concat();
    println!("sl1={}|{}|{}|{}|{}", joined, cat, empty_j, owned_j, owned_c);

    // `copy_from_slice` & `clone_from_slice` (whole array, subslice range, Vec<String>)
    let mut dst = [0i64; 6];
    let src = [11i64, 22, 33];
    dst[1..4].copy_from_slice(&src);
    let mut dst2 = [0i64; 3];
    dst2.clone_from_slice(&src);
    let mut sdst: Vec<String> = Vec::new();
    sdst.push(String::from("x"));
    sdst.push(String::from("y"));
    let mut ssrc: Vec<String> = Vec::new();
    ssrc.push(String::from("hello"));
    ssrc.push(String::from("world"));
    sdst.clone_from_slice(&ssrc);
    println!("sl2={} {} {} {} {} {}", dst[0], dst[1], dst[3], dst[4], dst2[2], sdst.join("+"));

    // `partition_point`
    let sorted = [2i64, 4, 6, 8, 10, 12];
    let p0 = sorted.partition_point(|&x| x < 1);
    let p1 = sorted.partition_point(|&x| x < 7);
    let p2 = sorted.partition_point(|&x| x <= 8);
    let p3 = sorted.partition_point(|&x| x < 99);
    println!("sl3={} {} {} {}", p0, p1, p2, p3);

    // `split_first` & `split_last` (normal, single-element, empty)
    let one = [77i64];
    let empty_sl: &[i64] = &[];
    let (f_val, f_len) = match sorted.split_first() {
        Some((h, t)) => (*h, t.len()),
        None => (-1, 0),
    };
    let (l_val, l_len) = match sorted.split_last() {
        Some((t, init)) => (*t, init.len()),
        None => (-1, 0),
    };
    let (o_val, o_len) = match one.split_last() {
        Some((t, init)) => (*t, init.len()),
        None => (-1, 0),
    };
    let e_none = empty_sl.split_first().is_none() && empty_sl.split_last().is_none();
    println!("sl4={} {} {} {} {} {} {}", f_val, f_len, l_val, l_len, o_val, o_len, e_none);
}

fn test_str_ergonomics() {
    // `replacen` (0, partial, full, char pattern, empty pattern on ASCII & UTF-8)
    let r0 = "a-b-c-d".replacen("-", "+", 0);
    let r2 = "a-b-c-d".replacen('-', "+", 2);
    let r9 = "a-b-c".replacen("-", "::", 9);
    let re1 = "ab".replacen("", "X", 2);
    let re3 = "ab".replacen("", "X", 3);
    let re0 = "".replacen("", "X", 1);
    let ru = "hé".replacen("", "-", 2);
    println!("st1={}|{}|{}|{}|{}|{}|{}", r0, r2, r9, re1, re3, re0, ru);

    // `find(|c| ...)` & `rfind(|c| ...)` (ASCII, UTF-8 byte offsets, not-found)
    let txt = "ab12cd34";
    let f_dig = txt.find(|c: char| c.is_ascii_digit()).unwrap_or(99);
    let r_dig = txt.rfind(|c: char| c.is_ascii_digit()).unwrap_or(99);
    let f_none = txt.find(|c: char| c == 'z').is_none();
    let utf = "héllo_9!";
    let uf = utf.find(|c: char| c == '_').unwrap_or(99);
    let ur = utf.rfind(|c: char| c.is_ascii_digit()).unwrap_or(99);
    println!("st2={} {} {} {} {}", f_dig, r_dig, f_none, uf, ur);

    // `split_terminator` & `rsplit_terminator` (trailing delim, no trailing, empty, single delim, empty pat)
    let t1: Vec<&str> = "a,b,".split_terminator(',').collect();
    let t2: Vec<&str> = "a,b".split_terminator(',').collect();
    let t3: Vec<&str> = "".split_terminator(',').collect();
    let t4: Vec<&str> = ",".split_terminator(',').collect();
    let t5: Vec<&str> = "a,,".split_terminator(',').collect();
    let r1: Vec<&str> = "a,b,".rsplit_terminator(',').collect();
    let r5: Vec<&str> = "a,,".rsplit_terminator(',').collect();
    let ep: Vec<&str> = "ab".split_terminator("").collect();
    let rep: Vec<&str> = "ab".rsplit_terminator("").collect();
    let epe: Vec<&str> = "".split_terminator("").collect();
    println!(
        "st3={}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
        t1.join(";"),
        t2.join(";"),
        t3.len(),
        t4.len(),
        t5.join(";"),
        r1.join(";"),
        r5.join(";"),
        ep.join(";"),
        rep.join(";"),
        epe.len()
    );
}

fn test_iter_generators() {
    // `once`, `empty`, `repeat` (qualified, `iter::`, and imported)
    let c1: Vec<i64> = std::iter::once(10i64).chain(20i64..23i64).chain(iter::once(99i64)).collect();
    let e_sum: i64 = empty::<i64>().map(|x| x * 2).sum();
    let e_chain: Vec<i64> = std::iter::empty::<i64>().chain(once(7i64)).collect();
    let rep: Vec<i64> = repeat(5i64).take(4).collect();
    let zip_rep: Vec<i64> = [1i64, 2, 3].iter().copied().zip(std::iter::repeat(10i64)).map(|(a, b)| a + b).collect();

    // `successors`: powers of 2 up to 64
    let pow2: Vec<i64> = successors(Some(1i64), |&n| if n < 64 { Some(n * 2) } else { None }).collect();

    // `from_fn`: Fibonacci first 8 numbers via stateful closure
    let mut fa: i64 = 0;
    let mut fb: i64 = 1;
    let fib: Vec<i64> = from_fn(|| {
        let cur = fa;
        let nxt = fa + fb;
        fa = fb;
        fb = nxt;
        Some(cur)
    })
    .take(8)
    .collect();

    // `for` loop directly over `std::iter::successors`
    let mut collatz_steps: i64 = 0;
    for _x in std::iter::successors(Some(6i64), |&n| {
        if n == 1 {
            None
        } else if n % 2 == 0 {
            Some(n / 2)
        } else {
            Some(3 * n + 1)
        }
    }) {
        collatz_steps += 1;
    }

    println!(
        "gen={} {} {} {} {} {} {} {} {}",
        c1.len(),
        c1[0] + c1[4],
        e_sum,
        e_chain[0],
        rep.iter().copied().sum::<i64>(),
        zip_rep[0] + zip_rep[2],
        pow2.len() as i64 * 100 + pow2[6],
        fib[7],
        collatz_steps
    );
}

fn test_deque_and_heap() {
    // `VecDeque`: collect, wrap-around `push_front`/`pop_front`/`push_back`, `iter()`, `iter().rev()`,
    // `contains`, `rotate_left`, `rotate_right`, `retain`
    let mut dq: VecDeque<i64> = (1i64..=6i64).collect();
    let _ = dq.pop_front();
    let _ = dq.pop_front();
    dq.push_front(10);
    dq.push_front(20);
    dq.push_back(7); // wraps around ring buffer!
    let has_10 = dq.contains(&10);
    let has_99 = dq.contains(&99);

    let fwd: Vec<i64> = dq.iter().copied().collect();
    let rev: Vec<i64> = dq.iter().rev().copied().collect();
    dq.rotate_left(2);
    let rot_l: Vec<i64> = dq.iter().copied().collect();
    dq.rotate_right(3);
    let rot_r: Vec<i64> = dq.iter().copied().collect();
    dq.retain(|&x| x % 2 == 0);
    let kept: Vec<i64> = dq.iter().copied().collect();

    // `BinaryHeap`: `.collect::<BinaryHeap<i64>>()` + `into_sorted_vec()`
    let raw = [42i64, 7, 19, 3, 42, 11, 25];
    let heap: BinaryHeap<i64> = raw.iter().copied().collect();
    let sorted = heap.into_sorted_vec();

    println!(
        "dq={} {} {} {} {} {} {} heap={} {} {}",
        has_10,
        has_99,
        fwd[0] * 100 + fwd[fwd.len() - 1],
        rev[0] * 100 + rev[rev.len() - 1],
        rot_l[0],
        rot_r[0],
        kept.iter().copied().sum::<i64>(),
        sorted.len(),
        sorted[0],
        sorted[sorted.len() - 1]
    );
}

fn main() {
    test_let_else();
    test_slice_ergonomics();
    test_str_ergonomics();
    test_iter_generators();
    test_deque_and_heap();
}
