//! Loops that store only where they find something, over memory whose second half may only be read: nothing is found
//! there. A vector that puts the old values back would write to it.

use std::hint::black_box as bb;

unsafe extern "C" {
    fn mmap(a: *mut u8, n: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn mprotect(a: *mut u8, n: usize, prot: i32) -> i32;
}

const PAGE: usize = 16384;

#[inline(never)]
unsafe fn clear_bytes(p: *mut u8, n: usize) -> u32 {
    let mut count = 0;
    for i in 0..n {
        unsafe {
            let v = *p.add(i);
            if v > 127 {
                *p.add(i) = v & 127;
                count += 1;
            }
        }
    }
    count
}

/// From the last to the first.
#[inline(never)]
unsafe fn clear_down(p: *mut u8, n: usize) {
    for i in (0..n).rev() {
        unsafe {
            let v = *p.add(i);
            if v > 127 {
                *p.add(i) = v - 127;
            }
        }
    }
}

#[inline(never)]
unsafe fn clear_words(p: *mut u32, n: usize) {
    for i in 0..n {
        unsafe {
            let v = *p.add(i);
            if v > 1 << 31 {
                *p.add(i) = v - (1 << 31);
            }
        }
    }
}

#[inline(never)]
fn upper(s: &mut [u8]) {
    for b in s {
        if *b >= b'a' && *b <= b'z' {
            *b -= 32;
        }
    }
}

#[inline(never)]
unsafe fn raise(a: *mut i16, b: *const i16, n: usize) {
    for i in 0..n {
        unsafe {
            if *a.add(i) < *b.add(i) {
                *a.add(i) = *b.add(i);
            }
        }
    }
}

/// The condition is about bytes, what is stored are numbers of 64 bits: the longest rounds.
#[inline(never)]
unsafe fn where_set(to: *mut u64, set: *const u8, n: usize) {
    for i in 0..n {
        unsafe {
            let v = *to.add(i);
            if *set.add(i) != 0 {
                *to.add(i) = v ^ 0xFFFF;
            }
        }
    }
}

fn main() {
    for (k, back) in [1usize, 5, 16, 37, 100, 200, 1000].into_iter().enumerate() {
        for n in [back, back + 7, back + 300] {
            unsafe {
                let anon = if cfg!(target_os = "linux") { 0x22 } else { 0x1002 };
                let m = mmap(std::ptr::null_mut(), 2 * PAGE, 3, anon, -1, 0);
                assert!(m as isize != -1);
                for i in 0..2 * PAGE {
                    *m.add(i) = b'A' + (i % 20) as u8;
                }
                // The last bytes in front of the border are hits.
                let edge = m.add(PAGE);
                let hits = || {
                    *edge.sub(1) = b'q';
                    *edge.sub(2) = 200;
                    *edge.sub(4) = 255;
                };
                hits();
                assert_eq!(mprotect(edge, PAGE, 1), 0);
                let start = edge.sub(back);
                let count = clear_bytes(bb(start), bb(n));
                upper(std::slice::from_raw_parts_mut(bb(start), bb(n)));
                hits();
                clear_down(bb(start), bb(n));
                let low = vec![0i16; n];
                raise(bb(edge.sub(2 * back) as *mut i16), low.as_ptr(), bb(n));
                *(edge.sub(4) as *mut u32) = (1 << 31) + 5000;
                clear_words(bb(edge.sub(4 * back) as *mut u32), bb(n));
                let set: Vec<u8> = (0..n).map(|i| (i < back && (i % 5 == 0 || i + 1 == back)) as u8).collect();
                where_set(bb(edge.sub(8 * back) as *mut u64), set.as_ptr(), bb(n));
                let sum = (0..2 * PAGE).fold(0u32, |s, i| s.rotate_left(3) ^ *m.add(i) as u32);
                println!("{k} {n}: {count} {sum:x}");
            }
        }
    }
}
