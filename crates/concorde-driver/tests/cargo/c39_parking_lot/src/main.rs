use parking_lot::{Condvar, Mutex, Once, RwLock, ReentrantMutex};
use std::sync::Arc;
use std::thread;

fn main() {
    let m = Arc::new(Mutex::new(0u64));
    let hs: Vec<_> = (0..4)
        .map(|i| {
            let m = m.clone();
            thread::spawn(move || {
                for _ in 0..1000 {
                    *m.lock() += i;
                }
            })
        })
        .collect();
    for h in hs {
        h.join().unwrap();
    }
    println!("mutex {}", *m.lock());
    let rw = RwLock::new(vec![1, 2, 3]);
    {
        let a = rw.read();
        let b = rw.read();
        println!("read {:?} {:?}", *a, b.len());
    }
    rw.write().push(4);
    println!("write {:?}", *rw.read());
    let pair = Arc::new((Mutex::new(false), Condvar::new()));
    let p2 = pair.clone();
    let t = thread::spawn(move || {
        *p2.0.lock() = true;
        p2.1.notify_one();
    });
    let mut g = pair.0.lock();
    while !*g {
        pair.1.wait(&mut g);
    }
    drop(g);
    t.join().unwrap();
    println!("condvar done");
    static O: Once = Once::new();
    let mut n = 0;
    O.call_once(|| n += 1);
    O.call_once(|| n += 1);
    println!("once {n} {:?}", O.state().done());
    let r = ReentrantMutex::new(5);
    let a = r.lock();
    let b = r.lock();
    println!("reentrant {} {}", *a, *b);
    println!("try {:?}", m.try_lock().map(|g| *g));
}
