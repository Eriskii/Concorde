use crossbeam_utils::atomic::AtomicCell;
use crossbeam_utils::{thread, Backoff, CachePadded};

fn main() {
    let padded = CachePadded::new(5u64);
    println!("{} {}", *padded, std::mem::align_of::<CachePadded<u64>>());
    let cell = AtomicCell::new(10i32);
    println!("{} {}", cell.fetch_add(5), cell.load());
    println!("{:?} {}", cell.compare_exchange(15, 20), cell.swap(1));
    println!("{}", AtomicCell::<u64>::is_lock_free());
    let counter = AtomicCell::new(0usize);
    let data = vec![1, 2, 3, 4, 5, 6, 7, 8];
    thread::scope(|s| {
        for chunk in data.chunks(2) {
            let counter = &counter;
            s.spawn(move |_| {
                let sum: usize = chunk.iter().sum();
                counter.fetch_add(sum);
            });
        }
    })
    .unwrap();
    println!("{}", counter.load());
    let b = Backoff::new();
    for _ in 0..3 {
        b.spin();
    }
    println!("{}", b.is_completed());
}
