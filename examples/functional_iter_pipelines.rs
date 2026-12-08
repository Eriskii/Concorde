fn max_i64(a: i64, b: i64) -> i64 {
    if a > b { a } else { b }
}

fn min_f64(a: f64, b: f64) -> f64 {
    if a < b { a } else { b }
}

fn sum_slice_squares_pos(xs: &[i64]) -> i64 {
    xs.iter().filter(|&&x| x > 0).map(|&x| x * x).sum::<i64>()
}

fn main() {
    // 1. Tail-return branchless OP_CMP_SELECT; OP_RET verification
    let m_i = max_i64(-12, 37) + max_i64(100, 42);
    let m_f = min_f64(3.5, 1.25) + min_f64(-2.0, 5.0);
    println!("tail_cmp_select={} fp={}", m_i, (m_f * 100.0) as i64);

    // 2. Range & float numeric pipelines
    let r_sum = (1i64..=10).sum::<i64>();
    let r_prod = (1i64..=6).product::<i64>();
    let r_fold = (1i64..=10).rev().skip(2).take(5).step_by(2).fold(0i64, |acc, x| acc * 10 + x);
    let floats: [f64; 4] = [1.5, 2.5, 3.0, 0.5];
    let f_sum: f64 = floats.iter().sum();
    let f_prod = floats.iter().copied().product::<f64>();
    println!(
        "ranges sum={} prod={} fold={} fsum={} fprod={}",
        r_sum,
        r_prod,
        r_fold,
        (f_sum * 10.0) as i64,
        (f_prod * 100.0) as i64
    );

    // 3. Slice/array filter, map, enumerate, any, all, position, find, min, max, nth, last
    let nums: [i64; 7] = [-5, 4, 12, -2, 42, 7, 25];
    let sq_pos = sum_slice_squares_pos(&nums);
    let enum_w = nums.iter().enumerate().filter(|&(i, &_v)| i % 2 == 0).map(|(i, &v)| (i as i64) * v).sum::<i64>();
    let any_neg = nums.iter().any(|&x| x < 0);
    let all_gt_m100 = nums.iter().all(|&x| x > -100);
    let all_pos = nums.iter().all(|&x| x > 0);
    let pos_hit = nums.iter().position(|&x| x == 42).unwrap_or(99);
    let pos_miss = nums.iter().position(|&x| x == 999).unwrap_or(99);
    let find_val = nums.iter().copied().find(|&x| x > 20).unwrap_or(-1);
    let find_ref = *nums.iter().find(|&&x| x > 20).unwrap();
    let min_val = nums.iter().copied().min().unwrap_or(0);
    let max_val = nums.iter().copied().max().unwrap_or(0);
    let min_ref = *nums.iter().min().unwrap();
    let max_ref = *nums.iter().max().unwrap();
    let empty: [i64; 0] = [];
    let empty_min_none = empty.iter().copied().min().is_none();
    let empty_last_none = empty.iter().copied().last().is_none();
    let nth_2 = nums.iter().copied().nth(2).unwrap_or(-1);
    let nth_oob = nums.iter().copied().nth(99).unwrap_or(-1);
    let last_v = nums.iter().copied().last().unwrap_or(-1);
    println!(
        "slice sq={} enum={} any={} all1={} all2={} pos={}/{} find={}/{}",
        sq_pos, enum_w, any_neg, all_gt_m100, all_pos, pos_hit, pos_miss, find_val, find_ref
    );
    println!(
        "extrema min={}/{} max={}/{} empty={}/{} nth={}/{} last={}",
        min_val, min_ref, max_val, max_ref, empty_min_none, empty_last_none, nth_2, nth_oob, last_v
    );

    // 4. Text, UTF-8 chars, split, filter_map, String collect
    let text = "hello   world\nfrom  eris\tgpu\nrust";
    let wc = text.split_whitespace().count();
    let lc = text.lines().count();
    let utf8 = "Aé€🦀!";
    let cc = utf8.chars().count();
    let ac = utf8.chars().filter(|&c| c.is_ascii()).count();
    let first_digit = "abc42xyz".chars().find(|&c| c.is_ascii_digit()).unwrap_or('?');
    let rev_s: String = "Aé€🦀".chars().rev().collect();
    let joined: String = "one,two,three".split(',').collect();
    let parsed_sum: i64 = "10,bad,-5,20,nope,30".split(',').filter_map(|s| s.parse::<i64>().ok()).sum();
    println!(
        "text wc={} lc={} cc={} ac={} dig={} rev={} join={} psum={}",
        wc,
        lc,
        cc,
        ac,
        first_digit,
        rev_s.as_str(),
        joined.as_str(),
        parsed_sum
    );

    // 5. Vec collect, for_each, adapted `for` loops, and subexpression hoisting
    let evens: Vec<i64> = nums.iter().copied().filter(|&x| x % 2 == 0).collect();
    let mut fe_acc = 0i64;
    nums.iter().copied().filter(|&x| x > 0).for_each(|x| {
        fe_acc += x;
    });
    let mut step_acc = 0i64;
    for x in (0i64..20).step_by(3).skip(1).take(4) {
        step_acc += x;
    }
    let mut big_cnt = 0i64;
    for x in nums.iter().copied().filter(|&v| v > 10) {
        big_cnt += x;
    }
    let a: [i64; 3] = [10, 20, 30];
    let b: [i64; 2] = [5, 7];
    let combo = a.iter().sum::<i64>() + b.iter().sum::<i64>();
    let has_42 = if nums.iter().any(|&x| x == 42) { 1i64 } else { 0i64 };
    println!(
        "hoist evens_len={} evens_sum={} fe={} step={} big={} combo={} has42={} inline={}",
        evens.len(),
        evens.iter().sum::<i64>(),
        fe_acc,
        step_acc,
        big_cnt,
        combo,
        has_42,
        (1i64..=5).map(|x| x * x).sum::<i64>()
    );
}
