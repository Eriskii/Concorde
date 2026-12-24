//! A loop reads memory only in rounds in which it is still there. What was read above the loop may be gone.

use std::ffi::{c_int, c_void};
use std::hint::black_box;

unsafe extern "C" {
    fn mmap(at: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) -> *mut c_void;
    fn munmap(at: *mut c_void, len: usize) -> c_int;
}

const LEN: usize = 1 << 24;

/// Memory that is unmapped as soon as it is given back.
fn map(first: u64) -> *mut u64 {
    let anonymous = if cfg!(target_os = "macos") { 0x1000 } else { 0x20 };
    let p = unsafe { mmap(std::ptr::null_mut(), LEN, 3, 2 | anonymous, -1, 0) } as *mut u64;
    assert!(p as isize != -1);
    unsafe { p.write(first) };
    p
}

#[inline(never)]
fn some_rounds(first: u64, from: u64, rounds: u64) -> u64 {
    let p = map(first);
    let mut sum = unsafe { *p };
    if from >= rounds {
        unsafe { munmap(p.cast(), LEN) };
    }
    for i in 0..rounds {
        if i >= from {
            sum += unsafe { *p } ^ i;
        } else {
            sum = sum.rotate_left(3) ^ i;
        }
    }
    sum
}

/// The same with an inner loop: the memory goes away between two of its runs.
#[inline(never)]
fn some_runs(first: u64, last: u64, rounds: u64) -> u64 {
    let p = map(first);
    let mut sum = unsafe { *p };
    for run in 0..4 {
        for i in 0..rounds {
            if run <= last {
                sum += unsafe { *p } ^ i;
            } else {
                sum = sum.rotate_left(5) ^ i;
            }
        }
        if run == last {
            unsafe { munmap(p.cast(), LEN) };
        }
    }
    sum
}

/// What a program does without a pointer of its own: large vectors that are dropped.
#[inline(never)]
fn vectors(n: usize, keep: usize, rounds: usize) -> u64 {
    let mut all: Vec<Option<Vec<u64>>> = (0..6).map(|k| Some(vec![k as u64 + 1; n])).collect();
    let mut sum = 0;
    for k in 0..all.len() {
        let slot = &mut all[k];
        sum += slot.as_ref().unwrap()[0];
        if k != keep {
            *slot = None;
        }
        for i in 0..rounds {
            match slot {
                Some(v) => sum += v[0] ^ i as u64,
                None => sum = sum.rotate_left(1) ^ i as u64,
            }
        }
    }
    sum
}

fn main() {
    for from in [0, 3, 8, 9, u64::MAX] {
        println!("{from}: {}", some_rounds(black_box(77), black_box(from), black_box(9)));
    }
    for last in [0, 1, 3, 7] {
        println!("{last}: {}", some_runs(black_box(5), black_box(last), black_box(6)));
    }
    for keep in [0, 5, 9] {
        println!("{keep}: {}", vectors(black_box(1 << 20), black_box(keep), black_box(7)));
    }
}
