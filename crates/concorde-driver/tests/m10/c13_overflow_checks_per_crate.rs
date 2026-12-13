//@ edition: 2021
//@ aux-build: ovfno.rs
//@ aux-build: ovfyes.rs
// std's `#[rustc_inherit_overflow_checks]` code (`RangeFromIter::next`, `Step::forward`, the closures of `Sum`) checks
// for overflow as the crate that instantiates it does: an instance requested from a library whose `-C
// overflow-checks` is not the user crate's is a copy of its own (`Key::inh`), for both libraries here, whatever this
// crate's setting (tests/ui `iterators/rangefrom-overflow-2crates.rs`; this crate without them: `c14`).
#![feature(new_range_api, step_trait)]

extern crate ovfno;
extern crate ovfyes;

fn main() {
    // (The panics' messages name std's files, which rustc spells as the local `rust-src` path.)
    std::panic::set_hook(Box::new(|_| {}));
    let mut iter_yes = std::range::RangeFrom::from(250_u8..).into_iter();
    let mut iter_no = iter_yes.clone();
    for _ in 250..=255 {
        let a = ovfno::next(&mut iter_yes.clone());
        let b = ovfyes::next(&mut iter_yes);
        let c = ovfyes::next(&mut iter_no.clone());
        let d = ovfno::next(&mut iter_no);
        print!("{a} {b} {c} {d}; ");
    }
    println!();
    // `iter_no` wrapped; `iter_yes` is exhausted: wraps without checks, panics with them.
    println!("{} {}", ovfyes::next(&mut iter_no.clone()), ovfno::next(&mut iter_no));
    println!("{}", ovfno::next(&mut iter_yes.clone()));
    let r = std::panic::catch_unwind(move || ovfyes::next(&mut iter_yes));
    println!("{}", r.is_err());

    println!("{}", ovfno::sum(&[200, 100]));
    println!("{}", std::panic::catch_unwind(|| ovfyes::sum(&[200, 100])).is_err());
    println!("{}", ovfno::step(255));
    println!("{}", std::panic::catch_unwind(|| ovfyes::step(255)).is_err());
    // A library's generic `a + b` is `<u8 as Add>::add` instantiated by this crate: this crate's checks.
    println!("{}", std::panic::catch_unwind(|| ovfno::add(250u8, 10)).is_err());
    println!("{}", ovfno::add(25u8, 10));
}
