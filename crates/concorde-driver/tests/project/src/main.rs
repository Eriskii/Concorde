//! What a user's project does: it uses its libraries, the proc macros, what the build script made, and std's macros.
use std::cell::RefCell;

mod macros;

include!(concat!(env!("OUT_DIR"), "/squares.rs"));

thread_local! { static SEEN: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) }; }
dep::numbered!(NUMBERS, 10, 20);

#[derive(pm::FieldNames, Debug, Clone, PartialEq, Default)]
struct Point {
    x: i32,
    label: String,
}

#[pm::twice]
fn note(n: &mut Vec<u32>) {
    n.push(dep::next());
}

fn main() {
    println!("{} {} {}", env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION"), env!("SCRIPT_SAYS"));
    println!("{} {} {:?} {LINES}", cfg!(from_script), cfg!(feature = "extra"), SQUARES);
    SEEN.with_borrow_mut(note);
    dep::LOG.with(|l| l.borrow_mut().push(format!("{:?}", SEEN.with_borrow(|s| s.clone()))));
    println!("{:?} {:?}", dep::LOG.with(|l| l.borrow().clone()), NUMBERS.with(|n| *n));
    let there = std::thread::spawn(|| (dep::next(), NUMBERS.with(|n| *n), SEEN.with_borrow(Vec::len)));
    println!("{:?}", there.join().unwrap());
    println!("{}", dep::count("to be or not to be".split(' ')));
    let p = Point { x: 3, label: "p".into() };
    println!("{:?} {p:?} {} {:?}", Point::FIELDS, p == Point::default(), pm::count!(a + b, (c d)));
    let mut calls = vec![];
    let applied = cdep::apply(|x| {
        calls.push(x);
        x * 2
    });
    println!("{} {} {applied} {calls:?}", cdep::sum3(1, 20, 300), cdep::calls());
    macros::all();
}
