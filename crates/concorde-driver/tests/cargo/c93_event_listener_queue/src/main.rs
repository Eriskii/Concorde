use atomic_waker::AtomicWaker;
use concurrent_queue::ConcurrentQueue;
use event_listener::{Event, Listener};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};
use std::task::{Wake, Waker};
use std::thread;

struct CountWaker(AtomicUsize);

impl Wake for CountWaker {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

fn main() {
    // 1. concurrent-queue: bounded & unbounded FIFO
    let bounded = ConcurrentQueue::bounded(4);
    for i in 0..4 {
        bounded.push(i * 10).unwrap();
    }
    assert!(bounded.push(99).is_err());
    let mut drained = Vec::new();
    while let Ok(v) = bounded.pop() {
        drained.push(v);
    }
    println!("bounded={drained:?}");

    // 2. event-listener + concurrent-queue producer/consumer across thread
    let q = Arc::new(ConcurrentQueue::unbounded());
    let ev = Arc::new(Event::new());
    let q2 = Arc::clone(&q);
    let ev2 = Arc::clone(&ev);
    let producer = thread::spawn(move || {
        for i in 1..=16u32 {
            q2.push(i * i).unwrap();
            ev2.notify(1);
        }
    });

    let mut sum = 0u32;
    let mut count = 0usize;
    while count < 16 {
        let listener = ev.listen();
        if let Ok(v) = q.pop() {
            sum += v;
            count += 1;
        } else {
            listener.wait();
        }
    }
    producer.join().unwrap();
    println!("ev_count={count} ev_sum={sum}");

    // 3. atomic-waker
    let aw = AtomicWaker::new();
    let counter = Arc::new(CountWaker(AtomicUsize::new(0)));
    let waker = Waker::from(Arc::clone(&counter));
    aw.register(&waker);
    aw.wake();
    aw.wake(); // second wake is no-op because waker was taken
    println!("wakes={}", counter.0.load(Ordering::SeqCst));

    // 4. parking parker/unparker
    let (parker, unparker) = parking::pair();
    let t = thread::spawn(move || {
        unparker.unpark();
    });
    parker.park();
    t.join().unwrap();
    println!("parked=ok");
}
