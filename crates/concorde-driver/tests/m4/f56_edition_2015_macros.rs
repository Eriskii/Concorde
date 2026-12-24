//@ edition: 2015
// Edition 2015 forms of the builtin macros (tests/ui `macro-comma-behavior-rpass.rs`, `macro-comma-support-rpass.rs`):
// `assert!(c, msg)` passes its message to the `panic!` in scope, which before 2021 takes one argument as it is
// (`assert!(c, "{}",)` panicked trying to format `{}`, and did not compile), also through `debug_assert!` (whose
// `assert!` is looked through to its caller's edition, as rustc's `use_panic_2021`); `unreachable!(msg)` displays its
// message; `cfg!(pred,)` takes a trailing comma; `include!` in statement and expression position (the loader parsed the
// included file as items and failed the build); `try!` with a trailing comma.
#![allow(non_fmt_panics, deprecated)]
use std::panic::catch_unwind;

fn payload(r: std::thread::Result<()>) -> String {
    match r {
        Ok(()) => "no panic".to_string(),
        Err(e) => {
            if let Some(s) = e.downcast_ref::<&str>() {
                format!("&str {:?}", s)
            } else if let Some(s) = e.downcast_ref::<String>() {
                format!("String {:?}", s)
            } else {
                "other".to_string()
            }
        }
    }
}

macro_rules! my_assert {
    ($($t:tt)*) => { assert!($($t)*) };
}

fn try_twice() -> Result<u8, ()> {
    let a = try!(Ok::<u8, ()>(3));
    let b = try!(Ok::<u8, ()>(4),);
    Ok(a + b)
}

fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    assert!(true, "{}",);
    debug_assert!(true, "{}",);
    println!("{}", payload(catch_unwind(|| { assert!(false, "{}",); })));
    println!("{}", payload(catch_unwind(|| { assert!(false, "{}"); })));
    println!("{}", payload(catch_unwind(|| { assert!(false, "{}", 5); })));
    println!("{}", payload(catch_unwind(|| { assert!(false); })));
    println!("{}", payload(catch_unwind(|| { debug_assert!(false, "{}",); })));
    println!("{}", payload(catch_unwind(|| { my_assert!(false, "{}"); })));
    println!("{}", payload(catch_unwind(|| { unreachable!("{}",); })));
    println!("{}", payload(catch_unwind(|| { unreachable!("{}"); })));
    println!("{}", payload(catch_unwind(|| { unreachable!(); })));
    println!("{}", payload(catch_unwind(|| { panic!("{}",); })));
    let s = String::from("owned");
    println!("{}", payload(catch_unwind(move || { assert!(false, s); })));
    println!("{} {} {}", cfg!(unix,), cfg!(target_pointer_width = "64",), cfg!(all(unix, not(windows)),));
    include!("f56_include/stmts.in");
    include!("f56_include/stmts.in",);
    let v = include!("f56_include/value.in");
    println!("{}", v);
    println!("{:?}", try_twice());
}
