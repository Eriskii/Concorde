// `resume_unwind` rethrows a payload without running the hook again; drops run on the way.
use std::panic;

struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

fn main() {
    let first = panic::catch_unwind(|| {
        panic!("first");
    })
    .unwrap_err();
    println!("caught first: {:?}", first.downcast_ref::<&str>());
    let again = panic::catch_unwind(panic::AssertUnwindSafe(move || {
        let _g = D("guard");
        panic::resume_unwind(first);
    }))
    .unwrap_err();
    println!("caught again: {:?}", again.downcast_ref::<&str>());
    let custom = panic::catch_unwind(|| {
        panic::resume_unwind(Box::new(1234u32));
    })
    .unwrap_err();
    println!("custom: {:?}", custom.downcast_ref::<u32>());
    let _last = D("last");
    panic::resume_unwind(Box::new("uncaught resume"));
}
