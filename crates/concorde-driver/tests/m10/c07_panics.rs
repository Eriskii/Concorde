//@ edition: 2021
//@ aux-build: loud.rs
// Locations across crates: `file!` in the library, a panic inside the library, a `#[track_caller]` function of the
// library blaming this file, library drops during unwinding, and overflow checks in the library (built at
// `opt-level=0`, so checked).
extern crate loud;

use loud::Noisy;

fn main() {
    let (f, l) = loud::here();
    println!("{f}:{l}");
    let r = std::panic::catch_unwind(|| {
        let _a = Noisy("a");
        loud::boom(5)
    });
    println!("caught {}", r.is_err());
    let r = std::panic::catch_unwind(|| loud::check(false));
    println!("caught {}", r.is_err());
    let r = std::panic::catch_unwind(|| loud::add(200, 100));
    println!("overflow caught {}", r.is_err());
    let _b = Noisy("b");
    println!("{}", loud::boom(1));
}
