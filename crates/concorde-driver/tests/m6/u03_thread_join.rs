// A panicking thread: its locals are dropped, `join` returns `Err` with the payload, `main` goes on.
use std::thread;

struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

fn main() {
    let h = thread::spawn(|| {
        let _t = D("thread local");
        panic!("thread failed");
    });
    let r = h.join();
    match r {
        Ok(()) => println!("joined ok"),
        Err(p) => println!("join error: {:?}", p.downcast_ref::<&str>()),
    }
    let h2 = thread::Builder::new()
        .name("worker".into())
        .spawn(|| {
            let v = vec![1, 2, 3];
            let i = v.len() + 2;
            v[i]
        })
        .unwrap();
    println!("worker is_err {}", h2.join().is_err());
    let h3 = thread::spawn(|| 40 + 2);
    println!("value {}", h3.join().unwrap());
}
