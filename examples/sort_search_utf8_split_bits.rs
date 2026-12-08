// Milestone 20 Real-Rust Showcase #23:
// Exercises:
//   - Native ARM64 hardware bit intrinsics (`CLZ`, `RBIT+CLZ`, `REV`, SIMD `CNT+ADDV+UMOV`):
//     `.leading_zeros()`, `.trailing_zeros()`, `.swap_bytes()`, `.count_ones()` on `u64`/`u32`/`i64`/`i32`/`u8`
//   - Full UTF-8 `str::chars()` decoding (1/2/3/4-byte codepoints + `.enumerate()` + `break`/`continue`)
//   - `str::split(pat)` with `char`, multi-byte UTF-8 `char`, `&str`, `String`, and empty `""` delimiters
//   - In-place O(n log n) heapsort `.sort()` on `[i64; N]`, `[u64; N]`, `&mut [i32]`, `[u8; N]`, `Vec<i64>`, `[bool; N]`
//   - Branchless `.binary_search(&x) -> Result<usize, usize>` + `Result::ok()` / `Result::err()`

fn bit_digest(x: u64, y: u32, z: i64, b: u8) -> u64 {
    let a = (x.count_ones() as u64)
        + (x.leading_zeros() as u64) * 10
        + (x.trailing_zeros() as u64) * 100
        + (x.swap_bytes() & 0xFFFF);
    let c = (y.count_ones() as u64)
        + (y.leading_zeros() as u64) * 10
        + (y.trailing_zeros() as u64) * 100
        + ((y.swap_bytes() as u64) & 0xFFFF);
    let d = (z.count_ones() as u64)
        + (z.leading_zeros() as u64) * 10
        + (z.trailing_zeros() as u64) * 100
        + ((z.swap_bytes() as u64) & 0xFFFF);
    let e = (b.count_ones() as u64)
        + (b.leading_zeros() as u64) * 10
        + (b.trailing_zeros() as u64) * 100
        + (b.swap_bytes() as u64);
    a + c + d + e
}

fn format_res(r: Result<usize, usize>) -> String {
    match r {
        Ok(i) => format!("Ok({})", i),
        Err(i) => format!("Err({})", i),
    }
}

fn main() {
    // 1. Hardware ARM64 bit intrinsics (runtime + constant-folded + edge cases)
    let x0: u64 = 0;
    let x1: u64 = 0x0123_4567_89AB_CDEF;
    let x2: u64 = u64::MAX;
    let y0: u32 = 0;
    let y1: u32 = 0x1234_5678;
    let z0: i64 = i64::MIN;
    let z1: i64 = -1;
    let b0: u8 = 0;
    let b1: u8 = 0b0010_1100;
    println!(
        "bits: {} {} {} {} {}",
        bit_digest(x0, y0, z0, b0),
        bit_digest(x1, y1, z1, b1),
        bit_digest(x2, 0x8000_0000, 0, 255),
        (0xDEAD_BEEFu32).swap_bytes(),
        (-16i32).trailing_zeros()
    );

    // 2. Full 1/2/3/4-byte UTF-8 `str::chars()` + `.enumerate()` + `break`/`continue`
    let utf8_s = "Aé€🦀!Ω";
    let mut cp_sum: u64 = 0;
    let mut char_cnt: usize = 0;
    for (i, ch) in utf8_s.chars().enumerate() {
        cp_sum += (ch as u64) * ((i + 1) as u64);
        char_cnt += 1;
        if ch == '!' {
            continue;
        }
    }
    let owned = String::from("🦀ok");
    let mut owned_sum: u64 = 0;
    for ch in owned.chars() {
        owned_sum += ch as u64;
        if ch == 'o' {
            break;
        }
    }
    let mut empty_cnt: usize = 0;
    for _ in "".chars() {
        empty_cnt += 1;
    }
    println!("chars: cnt={} sum={} owned={} empty={}", char_cnt, cp_sum, owned_sum, empty_cnt);

    // 3. `str::split(pat)` across char, &str, String, 4-byte UTF-8 char, trailing/leading/empty edge cases
    let mut csv_out = String::new();
    for (i, part) in "alpha,beta,,gamma,".split(',').enumerate() {
        if i > 0 {
            csv_out.push_str("|");
        }
        csv_out.push_str(part);
    }
    let mut empty_split_cnt: usize = 0;
    for p in "".split(',') {
        if p.is_empty() {
            empty_split_cnt += 1;
        }
    }
    let mut lead_cnt: usize = 0;
    let mut lead_len: usize = 0;
    for p in ",a".split(',') {
        lead_cnt += 1;
        lead_len += p.len();
    }
    let mut multi_out = String::new();
    let sep = String::from("::");
    for (i, p) in "x::yy::zzz::".split(&sep).enumerate() {
        if i > 0 {
            multi_out.push_str("/");
        }
        multi_out.push_str(p);
    }
    let mut crab_out = String::new();
    for (i, p) in "🦀hi🦀rust🦀".split('🦀').enumerate() {
        if i > 0 {
            crab_out.push_str("-");
        }
        crab_out.push_str(p);
    }
    let mut bound_cnt: usize = 0;
    let mut bound_bytes: usize = 0;
    for p in "Aé🦀".split("") {
        bound_cnt += 1;
        bound_bytes += p.len();
    }
    println!(
        "split: csv=[{}] empty={} lead={}/{} multi=[{}] crab=[{}] empty_pat={}/{}",
        csv_out, empty_split_cnt, lead_cnt, lead_len, multi_out, crab_out, bound_cnt, bound_bytes
    );

    // 4. In-place O(n log n) heapsort `.sort()` on signed, unsigned, i32 slice, u8 bytes, Vec, bool, empty/len1
    let mut signed = [42i64, -7, i64::MAX, 0, i64::MIN, 42, -100, 19, -7, 1, 999, -999];
    signed.sort();
    let mut unsigned = [u64::MAX, 5, 0, 0x8000_0000_0000_0000, 100, 5];
    unsigned.sort();
    let mut s32 = [9i32, -3, 0, -3, 100, -50, 7];
    let sl32: &mut [i32] = &mut s32[..];
    sl32.sort();
    let mut bytes = [b'z', b'a', b'm', b'a', 0u8, 255u8, b'B', b'9'];
    bytes.sort();
    let mut vec: Vec<i64> = vec![30, 10, 50, 20, 40, 10, -5];
    vec.sort();
    let mut flags = [true, false, true, false, false];
    flags.sort();
    let mut tiny = [7i64];
    (&mut tiny[0..0]).sort();
    (&mut tiny[0..1]).sort();

    println!(
        "sort: i64=[{},{},{},{}] u64=[{},{},{}] i32=[{},{},{}] u8=[{},{},{}] vec=[{},{},{}] bool=[{},{}] tiny={}",
        signed[0],
        signed[1],
        signed[10],
        signed[11],
        unsigned[0],
        unsigned[4],
        unsigned[5],
        sl32[0],
        sl32[3],
        sl32[6],
        bytes[0],
        bytes[3],
        bytes[7],
        vec[0],
        vec[3],
        vec[6],
        flags[2],
        flags[3],
        tiny[0]
    );

    // 5. Branchless `.binary_search(&x) -> Result<usize, usize>` + `Result::ok()` / `Result::err()`
    let empty_sl: &[i64] = &signed[0..0];
    let r_empty = empty_sl.binary_search(&10);
    let r_hit_min = signed.binary_search(&i64::MIN);
    let r_hit_mid = signed.binary_search(&19);
    let r_miss_mid = signed.binary_search(&20);
    let r_miss_hi = unsigned.binary_search(&u64::MAX);
    let r_u8_hit = bytes.binary_search(&b'm');
    let r_u8_miss = bytes.binary_search(&b'c');
    let r_vec_hit = vec.binary_search(&30);
    let r_vec_miss = vec.binary_search(&99);

    let ok_val = signed.binary_search(&19).ok().unwrap_or(999);
    let miss_ok = signed.binary_search(&20).ok().unwrap_or(888);
    let miss_err = vec.binary_search(&99).err().unwrap_or(777);
    println!(
        "bsearch: empty={} min={} mid={} miss={} umax={} u8={}/{} vec={}/{} ok={}/{}/{}",
        format_res(r_empty),
        format_res(r_hit_min),
        format_res(r_hit_mid),
        format_res(r_miss_mid),
        format_res(r_miss_hi),
        format_res(r_u8_hit),
        format_res(r_u8_miss),
        format_res(r_vec_hit),
        format_res(r_vec_miss),
        ok_val,
        miss_ok,
        miss_err
    );
}
