// Showcase #29 (Milestone 26):
// Generic Packed Aggregate Vec<T> (Vec<u8> stride-1, Vec<Point>, Vec<(i64, i64)>, Vec<&str>,
// Vec<String>, Vec<Option<i64>>), Vec::{insert, remove, swap_remove, dedup},
// Option::as_ref / Result::as_ref, &[ (T0, T1) ], and slice::{chunks_exact, chunks_exact_mut,
// rotate_left, rotate_right}.

#[derive(Copy, Clone, PartialEq, Eq)]
struct Point {
    x: i64,
    y: i64,
}

fn sum_pair_slice(pairs: &[(i64, i64)]) -> i64 {
    let mut acc: i64 = 0;
    for &(a, b) in pairs {
        acc += a * 10 + b;
    }
    acc
}

fn sum_bytes(bs: &[u8]) -> i64 {
    let mut s: i64 = 0;
    for &b in bs {
        s += b as i64;
    }
    s
}

fn peek_opt(o: &Option<i64>) -> Option<&i64> {
    o.as_ref()
}

fn test_vec_u8_packed() -> i64 {
    let mut bv: Vec<u8> = vec![5u8, 2u8, 8u8, 2u8, 2u8, 1u8, 9u8];
    bv.dedup();
    // [5, 2, 8, 2, 1, 9]
    bv.insert(2, 7u8);
    // [5, 2, 7, 8, 2, 1, 9]
    let rem = bv.remove(1); // 2 -> [5, 7, 8, 2, 1, 9]
    let srem = bv.swap_remove(0); // 5 -> [9, 7, 8, 2, 1]
    bv.sort(); // [1, 2, 7, 8, 9]
    let pos = bv.binary_search(&7u8).unwrap();
    let sl: &[u8] = bv.as_slice();
    let s1 = sum_bytes(sl); // 27
    let sub: &[u8] = &bv[1..4]; // [2, 7, 8] -> 17
    let s2 = sum_bytes(sub);
    bv.rotate_left(2); // [7, 8, 9, 1, 2]
    bv.rotate_right(1); // [2, 7, 8, 9, 1]
    let msl: &mut [u8] = bv.as_mut_slice();
    msl[0] = 3u8; // [3, 7, 8, 9, 1]
    let mut csum: i64 = 0;
    for ch in bv.chunks_exact(2) {
        // [3, 7], [8, 9] (drops trailing 1)
        csum += (ch[0] as i64) * 100 + (ch[1] as i64);
    }
    (rem as i64) * 10000 + (srem as i64) * 1000 + (pos as i64) * 100 + s1 + s2 + csum
}

fn test_vec_structs_and_tuples() -> i64 {
    let mut pts = vec![Point { x: 1, y: 2 }, Point { x: 1, y: 2 }, Point { x: 3, y: 4 }];
    pts.dedup();
    // [(1,2), (3,4)]
    pts.insert(1, Point { x: 5, y: 6 });
    // [(1,2), (5,6), (3,4)]
    pts[1].x += 10; // (15, 6)
    pts.rotate_left(1); // [(15,6), (3,4), (1,2)]
    let popped = pts.swap_remove(0); // (15,6); pts = [(1,2), (3,4)]
    pts.reverse(); // [(3,4), (1,2)]
    let expected = vec![Point { x: 3, y: 4 }, Point { x: 1, y: 2 }];
    let eq_ok: i64 = if pts == expected { 1 } else { 0 };
    let mut psum: i64 = popped.x + popped.y;
    for p in &pts {
        psum += p.x * 10 + p.y;
    }

    let arr_t: [(i64, i64); 3] = [(1, 2), (3, 4), (5, 6)];
    let mut pairs: Vec<(i64, i64)> = Vec::new();
    pairs.extend_from_slice(&arr_t);
    pairs.push((5, 6));
    pairs.dedup(); // [(1,2), (3,4), (5,6)]
    pairs.insert(0, (7, 8)); // [(7,8), (1,2), (3,4), (5,6)]
    let r0 = pairs.remove(2); // (3,4) -> [(7,8), (1,2), (5,6)]
    let t_slice_sum = sum_pair_slice(pairs.as_slice());
    let mut chunk_sum: i64 = 0;
    for ch in pairs.chunks_exact(2) {
        // [(7,8), (1,2)] (drops (5,6))
        chunk_sum += ch[0].0 + ch[0].1 + ch[1].0 + ch[1].1;
    }
    eq_ok * 100000 + psum * 1000 + (r0.0 + r0.1) * 100 + t_slice_sum + chunk_sum
}

fn test_vec_strings_and_options() -> i64 {
    let mut words = vec!["alpha", "alpha", "beta", "gamma", "delta"];
    words.dedup(); // ["alpha", "beta", "gamma", "delta"]
    words.rotate_right(1); // ["delta", "alpha", "beta", "gamma"]
    let removed = words.remove(2); // "beta" -> ["delta", "alpha", "gamma"]
    let mut wlen: i64 = removed.len() as i64;
    for w in &words {
        wlen = wlen * 10 + (w.len() as i64);
    }

    let mut owned: Vec<String> = Vec::new();
    owned.push(String::from("hi"));
    owned.push(String::from("hi"));
    owned.push(String::from("rust"));
    owned.push(String::from("gpu"));
    owned.dedup(); // ["hi", "rust", "gpu"]
    owned.insert(1, String::from("metal")); // ["hi", "metal", "rust", "gpu"]
    let sw = owned.swap_remove(0); // "hi"; owned = ["gpu", "metal", "rust"]
    let mut olen: i64 = sw.len() as i64;
    for s in &owned {
        olen = olen * 10 + (s.len() as i64);
    }

    let mut opts: Vec<Option<i64>> = Vec::new();
    opts.push(Some(10));
    opts.push(Some(10));
    opts.push(None);
    opts.push(None);
    opts.push(Some(25));
    opts.dedup(); // [Some(10), None, Some(25)]
    opts.reverse(); // [Some(25), None, Some(10)]
    let mut osum: i64 = 0;
    for &o in &opts {
        match o {
            Some(v) => osum = osum * 100 + v,
            None => osum = osum * 100 + 99,
        }
    }
    wlen + olen + osum
}

fn test_as_ref_and_chunks_exact_mut() -> i64 {
    // Non-Copy Option<String>::as_ref() borrows without moving!
    let os = Some(String::from("hello_world"));
    let len1 = os.as_ref().map(|s| s.len() as i64).unwrap_or(-1);
    let owned_s = os.unwrap(); // still alive & unmoved!
    let len2 = owned_s.len() as i64;

    // Option<i64>::as_ref() returned from helper function
    let oi = Some(42i64);
    let peeked = match peek_opt(&oi) {
        Some(r) => *r,
        None => 0,
    };

    // Non-Copy Result<String, i64>::as_ref() borrows without moving!
    let r_ok: Result<String, i64> = Ok(String::from("eris"));
    let rok_len = r_ok.as_ref().map(|s| s.len() as i64).unwrap_or(0);
    let rok_after = r_ok.unwrap().len() as i64;

    let r_err: Result<String, i64> = Err(77i64);
    let rerr_val = match r_err.as_ref() {
        Ok(_) => 0,
        Err(e) => *e,
    };
    let rerr_after = r_err.unwrap_err();

    // chunks_exact_mut & pipeline chunks_exact
    let mut data: [i64; 7] = [1, 2, 3, 4, 5, 6, 99];
    for ch in data.chunks_exact_mut(3) {
        ch.rotate_left(1); // [2, 3, 1], [5, 6, 4], trailing 99 untouched!
    }
    let sums: Vec<i64> = data.chunks_exact(3).map(|c| c[0] * 100 + c[1] * 10 + c[2]).collect();
    let pipe_val = sums[0] + sums[1] + data[6]; // 231 + 564 + 99 = 894

    len1 * 10000 + len2 * 1000 + peeked * 100 + rok_len * 10 + rok_after + rerr_val + rerr_after + pipe_val
}

fn main() {
    println!("u8={}", test_vec_u8_packed());
    println!("agg={}", test_vec_structs_and_tuples());
    println!("str_opt={}", test_vec_strings_and_options());
    println!("asref={}", test_as_ref_and_chunks_exact_mut());
}
