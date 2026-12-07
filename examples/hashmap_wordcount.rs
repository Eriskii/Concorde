// Showcase #18: Word Frequency Counter, Two-Sum, Sparse 2D Grid & Graph BFS
// Exercises Milestone 15 real-Rust features end-to-end:
//   - `use std::collections::{HashMap, HashSet};` (open-addressing hash tables with tombstones & growth)
//   - `HashMap<&str, i64>` (`get("word")`, `get_mut("word")` in-place `*v += 1`, `insert`, `remove`, `contains_key`)
//   - `HashMap<i64, i64>` (rehash growth across 100+ keys, tombstone purging, `with_capacity`, `default`, Two-Sum)
//   - `HashMap<(i64, i64), f64>` (tuple keys + IEEE-754 `f64` values + `Option<&f64>` `.copied()` / `Some(&v)`)
//   - `HashSet<&str>` & `HashSet<i64>` (`insert`, `contains`, `remove`, `clear`, `len`, `is_empty`)
//   - `Option<&T>` / `Option<&mut T>`, `Some(&v)` destructuring in `if let` & `match`, `.copied()` / `.cloned()`
//   - `std::mem::swap(&mut a, &mut b)` and `std::mem::replace(&mut dst, src)` on scalars, structs & `&str`

use std::collections::{HashMap, HashSet};
use std::mem::{replace, swap};

#[derive(Copy, Clone, PartialEq, Default)]
struct Stat {
    hits: i64,
    score: i64,
}

fn find_two_sum(nums: &[i64], target: i64) -> Option<(usize, usize)> {
    let mut seen: HashMap<i64, usize> = HashMap::with_capacity(nums.len());
    let mut i: usize = 0;
    while i < nums.len() {
        let need = target - nums[i];
        if let Some(&j) = seen.get(&need) {
            return Some((j, i));
        }
        seen.insert(nums[i], i);
        i += 1;
    }
    None
}

fn main() {
    // 1. Word frequency counting with `HashMap<&str, i64>` + `HashSet<&str>`
    let corpus = [
        "rust", "gpu", "metal", "rust", "compiler", "arm64", "gpu", "rust", "metal", "fast", "gpu", "rust", "zero",
        "llvm", "metal", "arm64", "rust", "fast", "compiler", "gpu", "metal", "rust",
    ];
    let mut counts: HashMap<&str, i64> = HashMap::new();
    let mut vocab: HashSet<&str> = HashSet::new();

    for &w in &corpus {
        vocab.insert(w);
        if let Some(c) = counts.get_mut(w) {
            *c += 1;
        } else {
            counts.insert(w, 1);
        }
    }

    assert_eq!(vocab.len(), 8);
    assert_eq!(counts.len(), 8);
    assert_eq!(vocab.contains("metal"), true);
    assert_eq!(vocab.contains("python"), false);
    assert_eq!(counts.contains_key("rust"), true);
    assert_eq!(counts.contains_key("java"), false);

    // `Option<&i64>` via `.copied()`, `if let Some(&v)`, `match { Some(&v) => ... }`, and `*opt.unwrap()`
    let rust_cnt = counts.get("rust").copied().unwrap_or(0);
    let gpu_cnt = match counts.get(&"gpu") {
        Some(&v) => v,
        None => -1,
    };
    let miss_cnt = match counts.get("missing") {
        Some(&v) => v,
        None => -1,
    };
    let metal_cnt = *counts.get("metal").unwrap();
    assert_eq!(rust_cnt, 6);
    assert_eq!(gpu_cnt, 4);
    assert_eq!(metal_cnt, 4);
    assert_eq!(miss_cnt, -1);

    // Overwrite returns `Some(old)` and `remove` returns `Some(old)` then `None`
    let old_llvm = counts.insert("llvm", 99);
    assert_eq!(old_llvm == Some(1), true);
    assert_eq!(counts.get("llvm").copied() == Some(99), true);
    let rem_llvm = counts.remove("llvm");
    assert_eq!(rem_llvm == Some(99), true);
    assert_eq!(counts.remove("llvm") == None, true);
    assert_eq!(counts.contains_key("llvm"), false);
    assert_eq!(counts.len(), 7);

    // Re-insert into tombstone slot & verify vocab remove/reinsert
    assert_eq!(counts.insert("llvm", 7) == None, true);
    assert_eq!(counts.get("llvm").copied().unwrap(), 7);
    assert_eq!(vocab.remove("zero"), true);
    assert_eq!(vocab.remove("zero"), false);
    assert_eq!(vocab.insert("zero"), true);
    assert_eq!(vocab.insert("zero"), false);

    // 2. Heavy growth + tombstone purge stress test on `HashMap<i64, i64>`
    let mut big: HashMap<i64, i64> = HashMap::default();
    let mut k: i64 = 0;
    while k < 120 {
        let prev = big.insert(k * 3 + 1, k * k);
        assert_eq!(prev == None, true);
        k += 1;
    }
    assert_eq!(big.len(), 120);

    // Remove all even-index entries (creating 60 tombstones)
    k = 0;
    while k < 120 {
        if k % 2 == 0 {
            let removed = big.remove(&(k * 3 + 1));
            assert_eq!(removed == Some(k * k), true);
        }
        k += 1;
    }
    assert_eq!(big.len(), 60);

    // Re-insert 40 new entries (triggers tombstone compaction / rehash) and verify all remaining values
    k = 500;
    while k < 540 {
        big.insert(k, k + 1000);
        k += 1;
    }
    assert_eq!(big.len(), 100);

    let mut big_sum: i64 = 0;
    k = 0;
    while k < 120 {
        let got = big.get(&(k * 3 + 1)).copied();
        if k % 2 == 1 {
            assert_eq!(got == Some(k * k), true);
            big_sum += got.unwrap();
        } else {
            assert_eq!(got == None, true);
        }
        k += 1;
    }
    k = 500;
    while k < 540 {
        big_sum += *big.get(&k).unwrap();
        k += 1;
    }

    // Clear resets len & empties all buckets cleanly
    big.clear();
    assert_eq!(big.is_empty(), true);
    assert_eq!(big.get(&4) == None, true);

    // 3. Two-Sum using `HashMap<i64, usize>` returning `Option<(usize, usize)>`
    let arr = [2i64, 7, 11, 15, 22, 31, 45];
    let pair = find_two_sum(&arr, 37).unwrap();
    assert_eq!(pair == (3, 4), true); // 15 + 22 = 37
    assert_eq!(find_two_sum(&arr, 999) == None, true);

    // 4. Sparse 2D grid `HashMap<(i64, i64), f64>` (tuple keys + IEEE-754 f64 values!)
    let mut grid: HashMap<(i64, i64), f64> = HashMap::new();
    grid.insert((0, 0), 1.25);
    grid.insert((3, 4), 2.5);
    grid.insert((-2, 7), 0.75);
    if let Some(cell) = grid.get_mut(&(3, 4)) {
        *cell = *cell + 1.0;
    }
    let g0 = grid.get(&(0, 0)).copied().unwrap_or(0.0);
    let g1 = match grid.get(&(3, 4)) {
        Some(&v) => v,
        None => 0.0,
    };
    let g2 = *grid.get(&(-2, 7)).unwrap();
    let grid_x100 = ((g0 + g1 + g2) * 100.0) as i64; // (1.25 + 3.5 + 0.75) * 100 = 550
    assert_eq!(grid_x100, 550);

    // 5. Graph BFS reachability using `HashSet<i64>` + `Vec<i64>`
    let mut visited: HashSet<i64> = HashSet::with_capacity(16);
    let mut queue: Vec<i64> = vec![1];
    visited.insert(1);
    let mut qh: usize = 0;
    while qh < queue.len() {
        let u = queue[qh];
        qh += 1;
        // Directed edges: u -> (u*2) % 13 and u -> (u + 5) % 13
        let n1 = (u * 2) % 13;
        let n2 = (u + 5) % 13;
        if visited.insert(n1) {
            queue.push(n1);
        }
        if visited.insert(n2) {
            queue.push(n2);
        }
    }
    assert_eq!(visited.len(), 13);

    // 6. `std::mem::swap` and `std::mem::replace` on scalars, structs & `&str`
    let mut a: i64 = 10;
    let mut b: i64 = 25;
    swap(&mut a, &mut b);
    assert_eq!(a, 25);
    assert_eq!(b, 10);

    let mut s1 = Stat { hits: 3, score: 100 };
    let mut s2 = Stat { hits: 9, score: 400 };
    std::mem::swap(&mut s1, &mut s2);
    assert_eq!(s1 == Stat { hits: 9, score: 400 }, true);
    assert_eq!(s2 == Stat { hits: 3, score: 100 }, true);

    let prev_stat = replace(&mut s1, Stat { hits: 12, score: 999 });
    assert_eq!(prev_stat == Stat { hits: 9, score: 400 }, true);
    assert_eq!(s1 == Stat { hits: 12, score: 999 }, true);

    let mut label: &str = "alpha";
    let old_label = std::mem::replace(&mut label, "beta");
    assert_eq!(old_label, "alpha");
    assert_eq!(label, "beta");

    println!(
        "rust={} gpu={} big={} pair=({},{}) grid={} bfs={} swap={}",
        rust_cnt,
        gpu_cnt,
        big_sum,
        pair.0,
        pair.1,
        grid_x100,
        visited.len(),
        s1.score + a
    );
}
