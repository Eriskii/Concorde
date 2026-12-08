// Milestone 21 Real-Rust Showcase #24:
// Exercises:
//   - Reverse `for` iterators (`.rev()`): `(a..b).rev()`, `(a..=b).rev()`, `.rev().enumerate()`,
//     `slice/array/Vec .iter().rev()`, `.iter_mut().rev()`, `str::bytes().rev()`, UTF-8 `str::chars().rev()`
//   - `String::pop() -> Option<char>` (1/2/3/4-byte UTF-8 popping)
//   - `str/String::repeat(n) -> String` & `str/String::replace(from, to) -> String` (incl. `""`, `char`, UTF-8)
//   - `slice/array/Vec::contains(&elem) -> bool` & `slice/array/Vec::is_sorted() -> bool`
//   - Fused 2-insn ARM64 `OP_CMP_SELECT` (`CMP+CSEL` & `FCMP+FCSEL`)

fn clamp_i64(x: i64, lo: i64, hi: i64) -> i64 {
    let t = if x < lo { lo } else { x };
    let u = if t > hi { hi } else { t };
    u
}

fn clamp_f64(x: f64, lo: f64, hi: f64) -> f64 {
    let t = if x < lo { lo } else { x };
    let u = if t > hi { hi } else { t };
    u
}

fn main() {
    // 1. Reverse range iterators: unsigned 0 boundaries, inclusive, empty, negative, `.enumerate()`, break/continue
    let mut r1: usize = 0;
    for (idx, v) in (0usize..5).rev().enumerate() {
        r1 = r1 * 10 + v + idx;
    }
    let mut r2: usize = 0;
    for v in (0usize..=4).rev() {
        if v == 2 {
            continue;
        }
        r2 = r2 * 10 + v;
    }
    let mut r_empty: usize = 0;
    for _ in (5usize..3).rev() {
        r_empty += 1;
    }
    for _ in (5usize..=3).rev() {
        r_empty += 1;
    }
    let mut r_neg: i64 = 0;
    for (i, v) in (-3i64..=2).rev().enumerate() {
        r_neg += v * ((i + 1) as i64);
        if v == -1 {
            break;
        }
    }
    println!("rev_rng: r1={} r2={} empty={} neg={}", r1, r2, r_empty, r_neg);

    // 2. Reverse collection iterators: array, slice, iter_mut, Vec, bytes, and full UTF-8 `.chars().rev()`
    let mut arr = [10i64, 20, 30, 40, 50];
    for (i, x) in arr.iter_mut().rev().enumerate() {
        *x += (i as i64) + 1;
    }
    let mut sl_acc: i64 = 0;
    let sl: &[i64] = &arr[..];
    for (i, &x) in sl.iter().rev().enumerate() {
        sl_acc += x * ((i + 1) as i64);
    }
    let v: Vec<i64> = vec![3, 1, 4, 1, 5];
    let mut v_acc: i64 = 0;
    for &x in v.iter().rev() {
        v_acc = v_acc * 10 + x;
    }
    let mut rev_bytes: u64 = 0;
    for (i, b) in "Rust".bytes().rev().enumerate() {
        rev_bytes += (b as u64) * ((i + 1) as u64);
    }
    let mut rev_chars = String::new();
    let mut rev_cp_w: u64 = 0;
    for (i, ch) in "Aé€🦀!Ω".chars().rev().enumerate() {
        rev_chars.push(ch);
        rev_cp_w += (ch as u64) * ((i + 1) as u64);
    }
    let mut rev_empty_c: usize = 0;
    for _ in "".chars().rev() {
        rev_empty_c += 1;
    }
    println!(
        "rev_col: arr=[{},{},{}] sl={} vec={} bytes={} chars=[{}] cp={} emp={}",
        arr[0], arr[2], arr[4], sl_acc, v_acc, rev_bytes, rev_chars, rev_cp_w, rev_empty_c
    );

    // 3. `String::pop() -> Option<char>` across 4/3/2/1-byte UTF-8 and empty `None`
    let mut sp = String::from("Aé€🦀");
    let mut popped_sum: u64 = 0;
    let mut popped_n: usize = 0;
    while let Some(ch) = sp.pop() {
        popped_n += 1;
        popped_sum = popped_sum * 3 + (ch as u64);
    }
    let pop_none = sp.pop().is_none();
    println!("pop: n={} sum={} empty={} none={}", popped_n, popped_sum, sp.is_empty(), pop_none);

    // 4. `str/String::repeat(n)` & `str/String::replace(from, to)`
    let rep3 = "ha🦀".repeat(3);
    let rep0 = "abc".repeat(0);
    let owned_rep = String::from("xy").repeat(4);
    let r_str = "foo-bar-foo-baz".replace("foo", "QUX");
    let r_chr = "a,b,c,".replace(',', " | ");
    let r_crab = "🦀go🦀rust🦀".replace('🦀', "!");
    let r_overlap = "aaaaa".replace("aa", "X");
    let r_empty_pat = "Aé🦀".replace("", "-");
    let r_empty_both = "".replace("", "*");
    let from_s = String::from("world");
    let to_s = String::from("Eris");
    let r_owned = String::from("hello world!").replace(&from_s, &to_s);
    println!(
        "str_ops: rep=[{}|{}|{}] repl=[{}|{}|{}|{}|{}|{}|{}]",
        rep3, rep0, owned_rep, r_str, r_chr, r_crab, r_overlap, r_empty_pat, r_empty_both, r_owned
    );

    // 5. `slice/array/Vec::contains(&elem)` & `is_sorted()`
    let mut nums = [5i64, -2, 9, 0, 5];
    let sorted_before = nums.is_sorted();
    nums.sort();
    let sorted_after = nums.is_sorted();
    let mut u8s = [9u8, 1, 4, 4, 2];
    let u8_before = u8s.is_sorted();
    u8s.sort();
    let u8_after = u8s.is_sorted();
    let v_sorted: Vec<i64> = vec![10, 20, 20, 30];
    let v_u8: Vec<u8> = vec![4, 9, 255];
    let empty_s: &[i64] = &nums[0..0];
    let f_ok = [-1.5f64, 0.0, 2.25, 9.0];
    let f_nan = [1.0f64, f64::NAN, 2.0];
    println!(
        "seq_ops: contains={}/{}/{}/{}/{} sorted={}/{}/{}/{}/{}/{}/{}/{}",
        nums.contains(&9),
        nums.contains(&7),
        u8s.contains(&4u8),
        v_sorted.contains(&20),
        v_u8.contains(&255u8),
        sorted_before,
        sorted_after,
        u8_before,
        u8_after,
        v_sorted.is_sorted(),
        empty_s.is_sorted(),
        f_ok.is_sorted(),
        f_nan.is_sorted()
    );

    // 6. Branchless `OP_CMP_SELECT` (integer & float clamp)
    let ci = clamp_i64(-10, 0, 100) + clamp_i64(42, 0, 100) + clamp_i64(250, 0, 100);
    let cf = clamp_f64(-3.5, 0.0, 10.0) + clamp_f64(4.25, 0.0, 10.0) + clamp_f64(25.0, 0.0, 10.0);
    println!("csel: ci={} cf_x100={}", ci, (cf * 100.0) as i64);
}
