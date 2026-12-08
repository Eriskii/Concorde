#![allow(unused)]

// Showcase #27: Zero-Allocation `Iterator::zip()` + `Iterator::chain()` & MIR Optimizer v5
// (Read-Only Fat-Pointer Slice-Header Promotion + Zero-Growth Loop-Backedge Inversion)

fn slice_swap_and_sum(a: &mut [i64], i: usize, j: usize) -> i64 {
    let tmp = a[i];
    a[i] = a[j];
    a[j] = tmp;
    let mut s: i64 = 0;
    let mut k: usize = 0;
    while k < a.len() {
        s += a[k];
        k += 1;
    }
    s
}

fn fp_step_count(mut x: f64, limit: f64) -> i64 {
    let mut steps: i64 = 0;
    while x < limit {
        x += 0.5;
        steps += 1;
    }
    steps
}

fn test_zip_pipelines() {
    let a: [i64; 5] = [2, 4, 6, 8, 10];
    let b: [i64; 5] = [1, 3, 5, 7, 9];
    let short: [i64; 3] = [100, 200, 300];

    // 1. Zero-allocation dot product via `.zip().map().sum()`
    let dot: i64 = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum::<i64>();
    // 2*1 + 4*3 + 6*5 + 8*7 + 10*9 = 2 + 12 + 30 + 56 + 90 = 190

    // 2. Unequal lengths truncate cleanly at shorter iterator
    let trunc_sum: i64 = a.iter().zip(short.iter()).map(|(&x, &y)| x + y).sum::<i64>();
    // (2+100) + (4+200) + (6+300) = 612

    // 3. `.rev()` on left side + `.filter()` + `.collect::<Vec<i64>>()`
    let rev_diff: Vec<i64> =
        a.iter().rev().zip(b.iter()).filter(|&(&x, &y)| x > y).map(|(&x, &y)| x - y).collect::<Vec<i64>>();
    // (10,1)->9, (8,3)->5, (6,5)->1, (4,7)->skip, (2,9)->skip => [9, 5, 1]

    // 4. `.copied().zip(.copied())` collecting mapped pairs + materialized `Option<(i64, i64)>` in `.find()`/`.nth()`/`.last()`!
    let pairs: Vec<i64> = a.iter().copied().zip(short.iter().copied()).map(|(x, y)| x * 1000 + y).collect::<Vec<i64>>();
    let found_pair: Option<(i64, i64)> = a.iter().copied().zip(b.iter().copied()).find(|&(x, y)| x + y == 15);
    let found_sum = match found_pair {
        Some(p) => p.0 * 10 + p.1,
        None => -1,
    };
    let nth_pair: Option<(i64, i64)> = a.iter().copied().zip(b.iter().copied()).nth(3);
    let nth_val = match nth_pair {
        Some(p) => p.0 * 10 + p.1,
        None => -1,
    };
    let last_pair: Option<(i64, i64)> = a.iter().copied().zip(short.iter().copied()).last();
    let last_val = match last_pair {
        Some(p) => p.0 + p.1,
        None => -1,
    };

    // 5. `.iter_mut().zip(.iter())` in-place mutation!
    let mut acc: [i64; 4] = [1, 2, 3, 4];
    let delta: [i64; 4] = [10, 20, 30, 40];
    for (dst, src) in acc.iter_mut().zip(delta.iter()) {
        *dst += *src * 2;
    }

    // 6. Range + `.rev()` + `.enumerate()` nested tuple destructuring `(i, (&x, &y))`
    let mut nested_acc: i64 = 0;
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        nested_acc += (i as i64 + 1) * (x - y);
    }
    // x - y == 1 for all 5 => 1 + 2 + 3 + 4 + 5 = 15

    let range_zip: i64 = (1i64..=5).zip((10i64..=14).rev()).map(|(x, y)| x * y).sum::<i64>();
    // 1*14 + 2*13 + 3*12 + 4*11 + 5*10 = 14 + 26 + 36 + 44 + 50 = 170

    let all_gt = a.iter().zip(b.iter()).all(|(&x, &y)| x > y);
    let any_eq = a.iter().zip(b.iter()).any(|(&x, &y)| x == y);
    let pos_11 = a.iter().zip(b.iter()).position(|(&x, &y)| x + y == 11);
    let pos_v = match pos_11 {
        Some(p) => p as i64,
        None => -1,
    };

    // 7. Bytes & UTF-8 chars `.zip()`!
    let byte_matches = "hello!".bytes().zip("hxllx!".bytes()).filter(|&(x, y)| x == y).count();
    let mut char_out = String::new();
    for (c1, c2) in "aé€🦀".chars().zip("12345".chars()) {
        char_out.push(c1);
        char_out.push(c2);
    }

    println!(
        "zip: dot={} trunc={} rev=[{},{},{}] pairs={} fnd={} nth={} last={}",
        dot,
        trunc_sum,
        rev_diff[0],
        rev_diff[1],
        rev_diff[2],
        pairs.len(),
        found_sum,
        nth_val,
        last_val
    );
    println!(
        "zip2: mut=[{},{},{},{}] nest={} rzip={} all={} any={} pos={} bm={} ch={}",
        acc[0], acc[1], acc[2], acc[3], nested_acc, range_zip, all_gt, any_eq, pos_v, byte_matches, char_out
    );
}

fn test_chain_pipelines() {
    let a: [i64; 3] = [1, 2, 3];
    let b: [i64; 3] = [10, 20, 30];
    let c: [i64; 2] = [100, 200];

    // 1. 3-way `.chain()` with `.copied().sum()`
    let sum3: i64 = a.iter().chain(b.iter()).chain(c.iter()).copied().sum::<i64>();
    // 6 + 60 + 300 = 366

    // 2. `.skip()` + `.take()` spanning across segment boundaries (early break from segment 2!)
    let mid: Vec<i64> = a.iter().chain(b.iter()).chain(c.iter()).copied().skip(2).take(4).collect::<Vec<i64>>();
    // [3, 10, 20, 30]

    // 3. `.step_by(2)` + `.enumerate()` across segments
    let stepped: i64 = (1i64..=3)
        .chain(10i64..=12)
        .chain(20i64..=21)
        .step_by(2)
        .enumerate()
        .map(|(i, x)| (i as i64 + 1) * x)
        .sum::<i64>();
    // seq: [1, 2, 3, 10, 11, 12, 20, 21] -> step_by(2): [1, 3, 11, 20]
    // 1*1 + 2*3 + 3*11 + 4*20 = 1 + 6 + 33 + 80 = 120

    // 4. `.find()` / `.position()` / `.nth()` early-exit in segment 1 vs segment 2
    let p_seg1 = a.iter().chain(b.iter()).position(|&x| x == 2);
    let p_seg2 = a.iter().chain(b.iter()).position(|&x| x == 20);
    let nth4: Option<i64> = a.iter().chain(b.iter()).copied().nth(4);
    let p1 = match p_seg1 {
        Some(v) => v as i64,
        None => -1,
    };
    let p2 = match p_seg2 {
        Some(v) => v as i64,
        None => -1,
    };
    let n4 = match nth4 {
        Some(v) => v,
        None => -1,
    };

    // 5. `for &x in a.iter().chain(b.iter())` with unlabeled `break` exiting ALL segments!
    let mut visited: i64 = 0;
    for &x in a.iter().chain(b.iter()).chain(c.iter()) {
        visited += x;
        if x == 10 {
            break;
        }
    }
    // 1 + 2 + 3 + 10 = 16 (must NOT visit 20, 30, 100, 200!)

    // 6. UTF-8 `.chars().chain(.chars()).collect::<String>()`
    let joined: String = "Hi ".chars().chain("é🦀!".chars()).collect::<String>();

    println!(
        "chain: sum3={} mid=[{},{},{},{}] step={} p1={} p2={} n4={} vis={} joined={}",
        sum3, mid[0], mid[1], mid[2], mid[3], stepped, p1, p2, n4, visited, joined
    );
}

fn main() {
    test_zip_pipelines();
    test_chain_pipelines();

    let mut data: [i64; 5] = [10, 20, 30, 40, 50];
    let s1 = slice_swap_and_sum(&mut data, 1, 4);
    let nan = 0.0 / 0.0;
    let f1 = fp_step_count(0.0, 3.0);
    let f2 = fp_step_count(3.0, 3.0);
    let f3 = fp_step_count(nan, 3.0);
    let f4 = fp_step_count(0.0, nan);
    println!("optv5: s1={} d1={} d4={} fp=[{},{},{},{}]", s1, data[1], data[4], f1, f2, f3, f4);
}
