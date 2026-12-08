#![allow(unused)]

// Milestone 18 Showcase:
//   - Branchless ARM64 `OP_SELECT` (`CSEL` for ints, `FCSEL` for promoted FP `d`-regs)
//     via 2-arm diamond & 1-arm guarded-MOV if-conversion plus branchless `min`/`max`/`clamp`/`abs`
//   - `str::lines()` & `str::split_whitespace()` iterators (+ `.enumerate()`, CRLF, edge cases)
//   - `slice::windows(k)`, `slice::chunks(k)`, and `slice::chunks_mut(k)` (+ `.enumerate()`,
//     arrays, byte slices, and `Vec<i64>`)

fn branchless_int_pick(a: i64, b: i64, c: i64) -> i64 {
    let mut r = if a < b { a } else { b };
    if c > r {
        r = c;
    }
    r
}

fn branchless_fp_pick(x: f64, y: f64) -> f64 {
    let lo = if x < y { x } else { y };
    let hi = x.max(y);
    let cl = (hi - lo).clamp(0.5, 4.5);
    lo + cl
}

fn scale_chunks_in_place(buf: &mut [i64], k: usize) {
    for (ci, chunk) in buf.chunks_mut(k).enumerate() {
        let bonus = (ci as i64 + 1) * 10;
        for j in 0..chunk.len() {
            chunk[j] = chunk[j] + bonus;
        }
    }
}

fn main() {
    // 1. Branchless OP_SELECT (CSEL & FCSEL) + min/max/clamp/abs
    let p1 = branchless_int_pick(12, 5, 9);
    let p2 = branchless_int_pick(12, 5, 2);
    let p3 = (-42i64).abs() + 17i64.min(8) + 3i64.max(11) + 99i64.clamp(-10, 25);
    let fp1 = branchless_fp_pick(2.25, 9.75);
    let fp2 = branchless_fp_pick(4.0, 4.25);
    println!("csel={} {} {} fp={} {}", p1, p2, p3, (fp1 * 100.0).round() as i64, (fp2 * 100.0).round() as i64);

    // 2. str::lines() — Unix \n, Windows \r\n, trailing newline, empty lines, lone \r
    let doc = "alpha\nbeta\r\n\ngamma\rdelta\n";
    let mut line_cnt: usize = 0;
    let mut line_len_hash: i64 = 0;
    for (li, line) in doc.lines().enumerate() {
        line_cnt += 1;
        line_len_hash = line_len_hash * 31 + (li as i64 + 1) * 100 + line.len() as i64;
        println!("L{}:[{}]", li, line);
    }
    let mut empty_lines = 0;
    for _ in "".lines() {
        empty_lines += 1;
    }
    let mut single_nl = 0;
    for l in "\n".lines() {
        single_nl += 1 + l.len();
    }
    println!("lines={} hash={} empty={} nl={}", line_cnt, line_len_hash, empty_lines, single_nl);

    // 3. str::split_whitespace() (+ .enumerate(), tabs/CRLF, continue/break, String receiver)
    let mut messy = String::from("  \t rust \r\n  metal   gpu\t\tarm64   STOP ignored ");
    let mut words = 0usize;
    let mut w_sum: i64 = 0;
    for (wi, w) in messy.split_whitespace().enumerate() {
        if w == "STOP" {
            break;
        }
        if w == "gpu" {
            continue;
        }
        words += 1;
        w_sum += (wi as i64 + 1) * (w.len() as i64);
        println!("W{}:{}", wi, w);
    }
    let mut blank_words = 0;
    for _ in "   \t\r\n  ".split_whitespace() {
        blank_words += 1;
    }
    println!("words={} wsum={} blank={}", words, w_sum, blank_words);

    // 4. slice::windows(k) on [i64; N], &[u8], and Vec<i64> (including k > len)
    let temps: [i64; 6] = [10, 14, 13, 19, 25, 22];
    let mut rise_cnt = 0;
    let mut win3_sum = 0;
    for (i, w) in temps.windows(3).enumerate() {
        if w[0] < w[1] && w[1] < w[2] {
            rise_cnt += 1;
        }
        win3_sum += (i as i64 + 1) * (w[0] + w[1] + w[2]);
    }
    let mut too_big = 0;
    for _ in temps.windows(9) {
        too_big += 1;
    }
    let dna = b"ATGACGTA";
    let mut cg_pairs = 0;
    for pair in dna.windows(2) {
        if pair[0] == b'C' && pair[1] == b'G' {
            cg_pairs += 1;
        }
    }
    let mut v: Vec<i64> = vec![2, 4, 6, 8, 10];
    let mut v_win_sum = 0;
    for w in v.windows(2) {
        v_win_sum += w[1] - w[0];
    }
    println!("win rise={} sum={} big={} cg={} vwin={}", rise_cnt, win3_sum, too_big, cg_pairs, v_win_sum);

    // 5. slice::chunks(k) & slice::chunks_mut(k) (+ .enumerate())
    let mut nums: [i64; 7] = [1, 2, 3, 4, 5, 6, 7];
    let mut chunk_sig: i64 = 0;
    for (ci, c) in nums.chunks(3).enumerate() {
        let mut s = 0;
        for &x in c {
            s += x;
        }
        chunk_sig = chunk_sig * 100 + (ci as i64 + 1) * 10 + c.len() as i64;
        println!("C{}:len={} sum={}", ci, c.len(), s);
    }
    scale_chunks_in_place(&mut nums, 3);
    for c in nums.chunks_mut(4) {
        c[0] *= 2;
    }
    println!(
        "mut={} {} {} {} {} {} {} sig={}",
        nums[0], nums[1], nums[2], nums[3], nums[4], nums[5], nums[6], chunk_sig
    );
}
