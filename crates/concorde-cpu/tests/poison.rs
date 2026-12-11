//! `CONCORDE_ALLOC_POISON`: a child process (this test binary again, with the variable set) checks what fresh and
//! freed blocks of each allocator hold.

#[global_allocator]
static ALLOC: concorde_cpu::mem::Counting = concorde_cpu::mem::Counting;

use concorde_cpu::mem::{POISON_FREED, POISON_FRESH};
use std::alloc::{GlobalAlloc, Layout};
use std::process::Command;

/// Allocates `size` bytes, checks they hold `fresh`, frees them, and checks the first 64 bytes after the link word
/// hold `freed` (small blocks: the freeing thread's list is not reused in between).
fn probe(size: usize, fresh: Option<u8>) {
    let l = Layout::from_size_align(size, 8).unwrap();
    // SAFETY: plain allocator calls on a layout of non-zero size.
    unsafe {
        let p = ALLOC.alloc(l);
        let got = std::slice::from_raw_parts(p, size);
        if let Some(f) = fresh {
            assert!(got.iter().all(|&b| b == f), "size {size}: fresh block not poisoned");
        }
        let z = ALLOC.alloc_zeroed(l);
        assert!(std::slice::from_raw_parts(z, size).iter().all(|&b| b == 0), "size {size}: alloc_zeroed");
        ALLOC.dealloc(z, l);
        let mut v: Vec<u8> = Vec::with_capacity(16);
        v.extend_from_slice(&[1; 16]);
        v.reserve_exact(size);
        let tail = std::slice::from_raw_parts(v.as_ptr().add(16), v.capacity() - 16);
        if let Some(f) = fresh {
            assert!(tail.iter().all(|&b| b == f), "size {size}: grown block not poisoned");
        }
        ALLOC.dealloc(p, l);
        if size <= concorde_cpu::small::MAX && fresh.is_some() {
            let after = std::slice::from_raw_parts(p.add(8), size.min(72) - 8);
            assert!(after.iter().all(|&b| b == POISON_FREED), "size {size}: freed block not poisoned");
        }
    }
}

#[test]
fn fresh_and_freed_blocks_are_poisoned() {
    match std::env::var("POISON_CHILD").as_deref() {
        Ok("1") => {
            for size in [16, 100, 1000, 32 << 10, 100 << 10] {
                probe(size, Some(POISON_FRESH));
            }
            // Large blocks read as zero until written, poisoning or not, at level 1.
            probe(1 << 20, Some(0));
            return;
        }
        Ok("2") => {
            for size in [16, 1000, 100 << 10, 1 << 20, 3 << 20] {
                probe(size, Some(POISON_FRESH));
            }
            return;
        }
        _ => {}
    }
    for level in ["1", "2"] {
        let out = Command::new(std::env::current_exe().unwrap())
            .args(["fresh_and_freed_blocks_are_poisoned", "--exact", "--test-threads=1"])
            .env("POISON_CHILD", level)
            .env("CONCORDE_ALLOC_POISON", level)
            .output()
            .unwrap();
        assert!(out.status.success(), "level {level}: {}", String::from_utf8_lossy(&out.stdout));
    }
}
