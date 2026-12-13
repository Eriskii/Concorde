// A panic on a spawned thread (its frames end at the thread's start), joined by the main thread.
use std::thread;

#[inline(never)]
fn work(items: Vec<u32>) -> u32 {
    items.iter().map(|&x| if x == 7 { panic!("seven") } else { x * 2 }).sum()
}

fn main() {
    let h = thread::Builder::new().name("worker".into()).spawn(|| work(vec![1, 2, 7])).unwrap();
    let r = h.join();
    println!("joined: {}", r.is_err());
}
