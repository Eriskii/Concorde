// Unwinding out of closures and iterator adapters: captured values, partially collected vectors, boxed closures.
use std::panic;

struct D(String);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

fn main() {
    let r = panic::catch_unwind(|| {
        let v: Vec<D> = (0..5)
            .map(|i| {
                if i == 3 {
                    panic!("map at {}", i);
                }
                D(format!("item {}", i))
            })
            .collect();
        v.len()
    });
    println!("collect: {}", r.is_err());
    let owned = D("captured".to_string());
    let f = move || {
        let _x = D("in closure".to_string());
        if owned.0.len() > 1 {
            panic!("closure panics");
        }
    };
    let r = panic::catch_unwind(f);
    println!("closure: {}", r.is_err());
    let boxed: Box<dyn FnOnce() -> u32 + panic::UnwindSafe> = Box::new(|| {
        let _y = D("boxed".to_string());
        panic!("boxed panics")
    });
    let r = panic::catch_unwind(boxed);
    println!("boxed: {}", r.is_err());
    let mut total = 0;
    let r = panic::catch_unwind(panic::AssertUnwindSafe(|| {
        [1, 2, 3, 0, 5].iter().for_each(|&x| total += 10 / x);
    }));
    println!("for_each: {} total {}", r.is_err(), total);
}
