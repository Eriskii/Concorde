//! PageBuf layout and the unit queue.

use std::sync::atomic::{AtomicU32, Ordering};

use concorde_cpu::{PageBuf, Pool, UnitQueue, page_size, round_up_page};

#[test]
fn page_buf_is_aligned_zeroed_and_page_rounded() {
    for len in [0usize, 1, 100, 16384, 16385, 3 << 20, 9 << 20] {
        let mut b = PageBuf::<u32>::zeroed(len).unwrap();
        assert_eq!(b.as_ptr() as usize % page_size(), 0);
        assert_eq!(b.map_len() % page_size(), 0);
        assert!(b.map_len() >= len * 4 && b.map_len() >= page_size());
        assert_eq!(b.len(), len);
        assert!(b.as_slice().iter().all(|&x| x == 0));
        // Writable across the 1 MiB mapping pieces.
        for (i, x) in b.as_mut_slice().iter_mut().enumerate() {
            *x = i as u32;
        }
        assert!(b.as_slice().iter().enumerate().all(|(i, &x)| x == i as u32));
    }
    assert_eq!(round_up_page(1), page_size());
    assert_eq!(round_up_page(page_size()), page_size());
    assert_eq!(round_up_page(page_size() + 1), 2 * page_size());
}

#[test]
fn zeroed_prefaulted_and_discard() {
    let pool = Pool::new(4);
    let mut b = PageBuf::<u8>::zeroed_prefaulted(5 << 20, 5 << 20, &pool).unwrap();
    b.as_mut_slice().fill(7);
    b.discard(0, b.map_len());
    // MADV_FREE gives the pages back lazily: each page reads as 7 or 0, never garbage.
    assert!(b.as_slice().iter().all(|&x| x == 7 || x == 0));
}

#[test]
fn page_buf_parts_round_trip() {
    let mut b = PageBuf::<u8>::zeroed(100).unwrap();
    b.as_mut_slice()[3] = 9;
    let (ptr, map_len, len) = b.into_raw_parts();
    assert_eq!((map_len, len), (page_size(), 100));
    assert_eq!(unsafe { *ptr.as_ptr().add(3) }, 9);
    assert_eq!(unsafe { libc::munmap(ptr.as_ptr().cast(), map_len) }, 0);
}

#[test]
fn unit_queue_hands_out_every_unit_once() {
    let threads = 6;
    let pool = Pool::new(threads);
    let n_files = 5;
    let q = UnitQueue::new(1000, n_files, threads).unwrap();
    unsafe { q.set_order(&[4, 3, 2, 1, 0]) };
    // Each file spawns 100 more units; every unit id must be processed exactly once.
    let seen: Vec<AtomicU32> = (0..1000).map(|_| AtomicU32::new(0)).collect();
    pool.run(&|_| {
        while let Some((first, count)) = q.take(pool.abort_flag()) {
            for p in first..first + count {
                let Some(id) = q.unit_at(p) else { return };
                seen[id as usize].fetch_add(1, Ordering::Relaxed);
                if (id as usize) < n_files {
                    let descs: Vec<[u32; 4]> = (0..100).map(|k| [id, k, 0, 0]).collect();
                    assert!(q.push_batch(&descs));
                    q.finish(id, [id, 0, 0, 0], 0, 0, 1, 1);
                }
            }
            q.done(count);
        }
    });
    let total = n_files + 5 * 100;
    assert_eq!(q.len(), total);
    assert!((0..total).all(|i| seen[i].load(Ordering::Relaxed) == 1));
    assert!((total..1000).all(|i| seen[i].load(Ordering::Relaxed) == 0));
    let (rows, len) = q.into_rows();
    assert_eq!(len, total);
    assert!(rows.as_slice()[..n_files].iter().all(|r| r[6] == 1));
}
