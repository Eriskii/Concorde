use static_assertions::{const_assert, assert_eq_size};
use std::cell::RefCell;

cfg_if::cfg_if! {
    if #[cfg(target_os = "nowhere")] {
        fn os() -> &'static str { "nowhere" }
    } else if #[cfg(unix)] {
        fn os() -> &'static str { "unix" }
    } else {
        fn os() -> &'static str { "other" }
    }
}

const_assert!(std::mem::size_of::<u64>() == 8);
assert_eq_size!(u32, [u8; 4]);

fn main() {
    println!("{}", os());
    let log = RefCell::new(Vec::new());
    {
        let _g = scopeguard::guard((), |_| log.borrow_mut().push("guard ran"));
        log.borrow_mut().push("body");
    }
    let mut v = scopeguard::guard(vec![1, 2, 3], |v| println!("dropping {v:?}"));
    v.push(4);
    let inner = scopeguard::ScopeGuard::into_inner(v);
    println!("{:?} {:?}", log.borrow(), inner);
    {
        scopeguard::defer! { println!("deferred"); }
        println!("before defer");
    }
}
