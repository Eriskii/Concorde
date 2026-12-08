#![allow(unused)]

use std::collections::{BinaryHeap, VecDeque};

// Milestone 19 Showcase:
//   - `std::collections::VecDeque<T>` (ring buffer, tuple elements, front/back/mut/get/grow)
//   - `std::collections::BinaryHeap<T>` (max-heap priority queue on signed & unsigned ints)
//   - `format!(...)` macro returning `String` (nested, non-Copy borrow, named/positional args)
//   - `.to_string()` on `&str`, `String`, `bool`, and signed/unsigned integers (incl. MIN/MAX)
//   - `str::parse::<i64|i32|isize|u64|u32|usize|u8>()` with exact overflow detection & `?`

fn parse_and_sum(line: &str) -> Result<i64, std::num::ParseIntError> {
    let mut sum: i64 = 0;
    for tok in line.split_whitespace() {
        let v = tok.parse::<i64>()?;
        sum += v;
    }
    Ok(sum)
}

fn bfs_grid_shortest_path() -> i64 {
    // 5x5 grid: 0 = open, 1 = wall
    let grid: [u8; 25] = [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0];
    let mut dist: [i64; 25] = [-1; 25];
    let mut q: VecDeque<(usize, usize)> = VecDeque::new();
    dist[0] = 0;
    q.push_back((0, 0));

    while let Some((r, c)) = q.pop_front() {
        let d = dist[r * 5 + c];
        if r == 4 && c == 4 {
            return d;
        }
        // 4-neighbor expansion
        if r > 0 {
            let ni = (r - 1) * 5 + c;
            if grid[ni] == 0 && dist[ni] < 0 {
                dist[ni] = d + 1;
                q.push_back((r - 1, c));
            }
        }
        if r + 1 < 5 {
            let ni = (r + 1) * 5 + c;
            if grid[ni] == 0 && dist[ni] < 0 {
                dist[ni] = d + 1;
                q.push_back((r + 1, c));
            }
        }
        if c > 0 {
            let ni = r * 5 + (c - 1);
            if grid[ni] == 0 && dist[ni] < 0 {
                dist[ni] = d + 1;
                q.push_back((r, c - 1));
            }
        }
        if c + 1 < 5 {
            let ni = r * 5 + (c + 1);
            if grid[ni] == 0 && dist[ni] < 0 {
                dist[ni] = d + 1;
                q.push_back((r, c + 1));
            }
        }
    }
    -1
}

fn main() {
    // 1. VecDeque<T> ring-buffer wraparound, grow, front/back/mut, and grid BFS
    let shortest = bfs_grid_shortest_path();
    let mut dq: VecDeque<i64> = VecDeque::new();
    for i in 0..12 {
        if i % 2 == 0 {
            dq.push_back(i * 10);
        } else {
            dq.push_front(-i);
        }
    }
    if let Some(f) = dq.front_mut() {
        *f += 1000;
    }
    if let Some(b) = dq.back_mut() {
        *b += 500;
    }
    let f_val = dq.front().copied().unwrap();
    let b_val = dq.back().copied().unwrap();
    let g_val = dq.get(3).copied().unwrap();
    let p_front = dq.pop_front().unwrap();
    let p_back = dq.pop_back().unwrap();
    println!("bfs={} dq len={} f={} b={} g3={} pf={} pb={}", shortest, dq.len(), f_val, b_val, g_val, p_front, p_back);

    // 2. BinaryHeap<T> max-heap (signed i64 and unsigned usize)
    let mut heap: BinaryHeap<i64> = BinaryHeap::new();
    let vals: [i64; 10] = [17, -5, 42, 0, 99, 42, -100, 8, 73, 19];
    for &x in &vals {
        heap.push(x);
    }
    let top_peek = heap.peek().copied().unwrap();
    let mut heap_out = String::new();
    let mut first = true;
    while let Some(v) = heap.pop() {
        if !first {
            heap_out.push_str(",");
        }
        first = false;
        heap_out.push_str(v.to_string().as_str());
    }
    let mut uheap: BinaryHeap<usize> = BinaryHeap::with_capacity(4);
    uheap.push(3);
    uheap.push(100);
    uheap.push(55);
    let u1 = uheap.pop().unwrap();
    let u2 = uheap.pop().unwrap();
    println!("heap peek={} sorted=[{}] u={},{}", top_peek, heap_out, u1, u2);

    // 3. format!() macro + .to_string() + non-Copy String borrowing + bool formatting
    let tag = String::from("eris");
    let f1 = format!("node={tag} dist={} ok={}", shortest, true);
    let f2 = format!("[{}|{}|{}]", tag, format!("neg={}", -42i64), 255u8.to_string());
    let s_min = (-9223372036854775807i64 - 1).to_string();
    let s_umax = 18446744073709551615u64.to_string();
    let s_bool = format!("{} {}", true.to_string(), false);
    println!("f1={} f2={}", f1, f2);
    println!("bounds={} {} bools={} raw={}", s_min, s_umax, s_bool, true);

    // 4. str::parse::<T>() exact valid, boundary, error & `?` propagation
    let pi64 = "-9223372036854775808".parse::<i64>().unwrap();
    let pi64_max = "+9223372036854775807".parse::<i64>().unwrap();
    let pu64 = "18446744073709551615".parse::<u64>().unwrap();
    let pi32 = "-2147483648".parse::<i32>().unwrap();
    let pu32 = "4294967295".parse::<u32>().unwrap();
    let pusz = "000042".parse::<usize>().unwrap();
    let pu8 = "255".parse::<u8>().unwrap();
    println!("parsed {} {} {} {} {} {} {}", pi64, pi64_max, pu64, pi32, pu32, pusz, pu8);

    let mut errs = 0;
    if "".parse::<i64>().is_err() {
        errs += 1;
    }
    if "+".parse::<i64>().is_err() {
        errs += 1;
    }
    if "-".parse::<i64>().is_err() {
        errs += 1;
    }
    if "-1".parse::<u64>().is_err() {
        errs += 1;
    }
    if "9223372036854775808".parse::<i64>().is_err() {
        errs += 1;
    }
    if "-9223372036854775809".parse::<i64>().is_err() {
        errs += 1;
    }
    if "18446744073709551616".parse::<u64>().is_err() {
        errs += 1;
    }
    if "256".parse::<u8>().is_err() {
        errs += 1;
    }
    if "12x".parse::<i64>().is_err() {
        errs += 1;
    }
    if " 42".parse::<i64>().is_err() {
        errs += 1;
    }
    let sum_ok = parse_and_sum("10 -3 +25 8").unwrap();
    let sum_bad = parse_and_sum("10 oops 5").is_err();
    println!("parse_errs={} sum_ok={} sum_bad={}", errs, sum_ok, sum_bad);
}
