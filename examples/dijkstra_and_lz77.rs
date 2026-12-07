//! Milestone 12 Real-Rust Showcase:
//! - Binary Min-Heap & Dijkstra Shortest-Path Router
//! - LZ77 Sliding-Window Compressor & Lossless Decompressor
//! - Bitboard / Endian Intrinsics (`count_ones`, `leading_zeros`, `trailing_zeros`, `swap_bytes`)
//! - Slice/Array In-Place `.swap()`, `.reverse()`, `.fill()` (u8, i64, and structs!)
//! - Saturating arithmetic, signed `.abs()`, `.clamp()`, width-exact compound ops
//! - Control-flow reassignment (`x = if/match/loop/{...}`) & inline `{ let ...; expr }` blocks
//! - Multi-byte UTF-8 `char` literals (`'é'`, `'€'`, `'🦀'`), `'\xHH'`, `'\u{...}'`, `String::truncate`, `expect`

#[derive(Copy, Clone)]
struct Pair {
    key: i64,
    val: i64,
}

fn heap_push(heap: &mut Vec<i64>, dist_node: i64) {
    heap.push(dist_node);
    let mut i: usize = heap.len().saturating_sub(1);
    while i > 0 {
        let parent: usize = (i - 1) / 2;
        if heap[i] < heap[parent] {
            heap.swap(i, parent);
            i = parent;
        } else {
            break;
        }
    }
}

fn heap_pop_min(heap: &mut Vec<i64>) -> i64 {
    let last: usize = heap.len().saturating_sub(1);
    let top: i64 = heap[0];
    heap[0] = heap[last];
    heap.truncate(last);
    let n: usize = heap.len();
    let mut i: usize = 0;
    loop {
        let left: usize = 2 * i + 1;
        let right: usize = 2 * i + 2;
        let mut smallest: usize = i;
        if left < n && heap[left] < heap[smallest] {
            smallest = left;
        }
        if right < n && heap[right] < heap[smallest] {
            smallest = right;
        }
        if smallest != i {
            heap.swap(i, smallest);
            i = smallest;
        } else {
            break;
        }
    }
    top
}

fn run_dijkstra() -> i64 {
    // 8-node directed weighted graph encoded in flat adjacency arrays
    let n: usize = 8;
    let inf: i64 = 1_000_000;
    let mut adj = [0i64; 64];
    adj.fill(inf);

    // Build deterministic sparse graph with shortcuts & cycles
    let edges_u = [0usize, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 6, 1, 5];
    let edges_v = [1usize, 2, 2, 3, 4, 5, 5, 6, 6, 7, 7, 7, 3, 4, 2];
    let edges_w = [4i64, 2, 1, 7, 3, 8, 2, 1, 5, 9, 3, 2, 4, 6, 1];
    for i in 0..edges_u.len() {
        adj[edges_u[i] * n + edges_v[i]] = edges_w[i];
    }

    let mut dist: Vec<i64> = Vec::new();
    dist.reserve(16);
    dist.resize(n, inf);
    dist[0] = 0;

    let mut heap: Vec<i64> = Vec::with_capacity(32);
    heap_push(&mut heap, 0);

    while !heap.is_empty() {
        let packed: i64 = heap_pop_min(&mut heap);
        let d: i64 = packed >> 8;
        let u: usize = (packed & 0xFF) as usize;
        if d > dist[u] {
            continue;
        }
        for v in 0..n {
            let w: i64 = adj[u * n + v];
            if w < inf {
                let nd: i64 = d.saturating_add(w);
                if nd < dist[v] {
                    dist[v] = nd;
                    heap_push(&mut heap, (nd << 8) | (v as i64));
                }
            }
        }
    }

    // Checksum of all shortest distances from node 0
    let mut sum: i64 = 0;
    for (i, d) in dist.iter().enumerate() {
        sum += ((i as i64) + 1) * d;
    }
    sum
}

fn lz77_roundtrip(src: &[u8]) -> i64 {
    let n: usize = src.len();
    // Tokens stored as packed i64: (off << 16) | (len << 8) | next_byte
    let mut toks: Vec<i64> = Vec::with_capacity(64);
    let mut pos: usize = 0;
    while pos < n {
        let win_start: usize = pos.saturating_sub(32);
        let mut best_off: usize = 0;
        let mut best_len: usize = 0;
        let mut s: usize = win_start;
        while s < pos {
            let mut m: usize = 0;
            while pos + m + 1 < n && m < 15 && src[s + m] == src[pos + m] {
                m += 1;
            }
            if m > best_len {
                best_len = m;
                best_off = pos - s;
            }
            s += 1;
        }
        let next_b: u8 = src[pos + best_len];
        let tok: i64 = ((best_off as i64) << 16) | ((best_len as i64) << 8) | (next_b as i64);
        toks.push(tok);
        pos += best_len + 1;
    }

    // Decompress into a fresh byte buffer and verify exact equality
    let mut out = [0u8; 128];
    let mut out_len: usize = 0;
    for tok in toks.iter() {
        let off: usize = ((tok >> 16) & 0xFF) as usize;
        let mlen: usize = ((tok >> 8) & 0xFF) as usize;
        let nb: u8 = (tok & 0xFF) as u8;
        let mut k: usize = 0;
        while k < mlen {
            let b: u8 = out[out_len - off];
            out[out_len] = b;
            out_len += 1;
            k += 1;
        }
        out[out_len] = nb;
        out_len += 1;
    }
    assert_eq!(out_len, n);
    assert!(&out[0..out_len] == src);
    (toks.len() as i64) * 1000 + (out_len as i64)
}

fn test_bit_intrinsics_and_sat() -> i64 {
    let mut acc: i64 = 0;
    let x64: u64 = 0x0123_4567_89AB_CDEFu64;
    acc += x64.count_ones() as i64;
    acc += x64.leading_zeros() as i64;
    acc += x64.trailing_zeros() as i64;
    acc += (0u64.leading_zeros() as i64) * 10 + (0u64.trailing_zeros() as i64);
    assert_eq!(x64.swap_bytes(), 0xEFCD_AB89_6745_2301u64);
    assert_eq!(x64.swap_bytes().swap_bytes(), x64);

    let x32: u32 = 0x1234_5678u32;
    acc += x32.count_ones() as i64;
    acc += x32.leading_zeros() as i64;
    acc += x32.trailing_zeros() as i64;
    acc += (0u32.leading_zeros() as i64) + (0u32.trailing_zeros() as i64);
    assert_eq!(x32.swap_bytes(), 0x7856_3412u32);

    let xb: u8 = 0x5Au8;
    acc += xb.count_ones() as i64;
    acc += xb.leading_zeros() as i64;
    acc += xb.trailing_zeros() as i64;
    acc += (0u8.leading_zeros() as i64) + (0u8.trailing_zeros() as i64);
    assert_eq!(xb.swap_bytes(), 0x5Au8);

    let neg32: i32 = -8i32;
    assert_eq!(neg32.abs(), 8i32);
    assert_eq!(neg32.trailing_zeros(), 3u32);
    assert_eq!(neg32.leading_zeros(), 0u32);
    assert_eq!(neg32.count_ones(), 29u32);
    assert_eq!((-12345i64).abs(), 12345i64);

    // Saturating arithmetic edge cases across u8, u32, u64, i32, i64
    assert_eq!(250u8.saturating_add(20u8), 255u8);
    assert_eq!(5u8.saturating_sub(20u8), 0u8);
    assert_eq!(0xFFFF_FFF0u32.saturating_add(100u32), 0xFFFF_FFFFu32);
    assert_eq!(10u32.saturating_sub(50u32), 0u32);
    let max_u64: u64 = 0xFFFF_FFFF_FFFF_FFFFu64;
    assert_eq!(max_u64.saturating_add(1u64), max_u64);
    assert_eq!(3u64.saturating_sub(99u64), 0u64);
    let max_i32: i32 = 2147483647i32;
    let min_i32: i32 = -2147483647i32 - 1i32;
    assert_eq!(max_i32.saturating_add(100i32), max_i32);
    assert_eq!(min_i32.saturating_sub(100i32), min_i32);
    let max_i64: i64 = 9223372036854775807i64;
    let min_i64: i64 = -9223372036854775807i64 - 1i64;
    assert_eq!(max_i64.saturating_add(5i64), max_i64);
    assert_eq!(min_i64.saturating_sub(5i64), min_i64);

    // Clamp across integers & f64
    acc += (-5i64).clamp(0, 10) + 50i64.clamp(0, 10) + 7i64.clamp(0, 10);
    let f: f64 = 3.5f64.clamp(0.0, 2.5) + (-1.5f64).clamp(0.0, 2.5);
    acc += (f * 10.0) as i64;

    // Width-exact compound shift/bitops on u32 & u8
    let mut w32: u32 = 0x8000_0001u32;
    w32 <<= 1;
    assert_eq!(w32, 2u32);
    let mut wb: u8 = 0x81u8;
    wb <<= 1;
    assert_eq!(wb, 2u8);
    assert_eq!(200u8.wrapping_add(100u8), 44u8);

    acc
}

fn test_slices_blocks_reassignment_and_utf8() -> i64 {
    // Slice/Array in-place swap, reverse, fill on i64, u8, and struct elements
    let mut nums = [10i64, 20, 30, 40, 50];
    nums.swap(1, 3);
    nums.reverse();
    let s_nums: &mut [i64] = &mut nums[1..4];
    s_nums.reverse();
    let mut acc: i64 = nums[0] + nums[1] * 2 + nums[2] * 3 + nums[3] * 4 + nums[4] * 5;

    let mut bytes = [b'a', b'b', b'c', b'd', b'e'];
    bytes.swap(0, 4);
    bytes.reverse();
    assert_eq!(bytes[0], b'a');
    assert_eq!(bytes[1], b'd');
    assert_eq!(bytes[4], b'e');
    bytes.fill(b'\x2a');
    assert_eq!(bytes[2], 42u8);

    let mut pairs = [Pair { key: 0, val: 0 }; 4];
    pairs.fill(Pair { key: 7, val: 11 });
    pairs[0] = Pair { key: 1, val: 2 };
    pairs[3] = Pair { key: 9, val: 13 };
    pairs.swap(0, 2);
    pairs.reverse();
    acc += pairs[0].key * 100 + pairs[1].val * 10 + pairs[3].key;

    // Control-flow reassignment (`x = if`, `x = match`, `x = 'lbl: loop`, `x = { ... }`)
    let mut x: i64 = 1;
    acc += x;
    x = if acc > 100 {
        let t = acc % 97;
        t * 3
    } else {
        let t = 5;
        t + 1
    };
    x = match x % 4 {
        0 => {
            let k = x + 10;
            k
        }
        1 | 2 => x + 20,
        _ => x + 30,
    };
    let mut c: i64 = 0;
    x = 'find: loop {
        c += 1;
        if c * c > x {
            break 'find c * 10 + x;
        }
    };
    x = {
        let half = x / 2;
        half + 7
    };

    // Inline `{ let ...; expr }` blocks & multi-statement inline `if` inside sub-expressions
    let expr_v: i64 =
        10 + {
            let a = x % 31;
            let b = a * 2 + 3;
            b
        } + if x > 10 {
            let m = 4;
            m * 5
        } else {
            let m = 2;
            m * 3
        };
    acc += x + expr_v;

    // Multi-byte UTF-8 char literals, `\xHH`, `\u{...}`, String::push, String::truncate, expect
    let c1: char = 'é';
    let c2: char = '€';
    let c3: char = '🦀';
    let c4: char = '\u{1F980}';
    let c5: char = '\x7f';
    assert_eq!(c3, c4);
    assert_eq!(c1 as u32, 0xE9u32);
    assert_eq!(c2 as u32, 0x20ACu32);
    assert_eq!(c3 as u32, 0x1F980u32);
    assert_eq!(c5 as u32, 0x7Fu32);

    let mut s = String::new();
    s.push(c1);
    s.push(c2);
    s.push(c3);
    s.push_str("\u{03BB}\x21");
    assert_eq!(s.len(), 2 + 3 + 4 + 2 + 1);
    assert!(s.as_str() == "é€🦀\u{03BB}!");
    s.truncate(5);
    assert!(s.as_str() == "é€");

    let opt: Option<i64> = Option::<i64>::Some(42);
    let res: Result<i64, i64> = Result::<i64, i64>::Ok(58);
    acc += opt.expect("some") + res.expect("ok");
    acc
}

fn main() {
    let d_sum: i64 = run_dijkstra();
    let sample: &str = "abracadabra_abracadabra_banana_bandana_abracadabra!";
    let lz_score: i64 = lz77_roundtrip(sample.as_bytes());
    let bit_score: i64 = test_bit_intrinsics_and_sat();
    let misc_score: i64 = test_slices_blocks_reassignment_and_utf8();

    println!("{}", d_sum);
    println!("{}", lz_score);
    println!("{}", bit_score);
    println!("{}", misc_score);
}
