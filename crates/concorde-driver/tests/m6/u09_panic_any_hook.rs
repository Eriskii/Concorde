// `panic_any` with a custom payload, and a custom panic hook (`set_hook`/`take_hook`).
use std::panic;

#[derive(Debug)]
struct MyErr {
    code: i32,
}

fn main() {
    let r = panic::catch_unwind(|| {
        panic::panic_any(MyErr { code: 7 });
    });
    let e = r.unwrap_err();
    println!("payload {:?}", e.downcast_ref::<MyErr>());
    panic::set_hook(Box::new(|info| {
        let msg = info.payload().downcast_ref::<&str>().copied().unwrap_or("?");
        println!("hook: {} at line {}", msg, info.location().map_or(0, |l| l.line()));
    }));
    let r = panic::catch_unwind(|| {
        panic!("with hook");
    });
    println!("hooked caught {}", r.is_err());
    let _ = panic::take_hook();
    let r = panic::catch_unwind(|| {
        panic!("default hook again");
    });
    println!("default caught {}", r.is_err());
}
