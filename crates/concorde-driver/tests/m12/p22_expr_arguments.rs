//@ proc-macro: bang.rs
// Peel one None group leaving rest comma list.
extern crate bang;

macro_rules! args {
    ($($arg:expr),*) => { bang::expr_args!($($arg,)*) };
}
macro_rules! forward {
    ($arg:expr) => { args!($arg) };
}
macro_rules! composed {
    ($arg:expr) => { args!($arg + 1, if true { $arg } else { 2 }) };
}
macro_rules! raw {
    ($id:ident $tt:tt) => { bang::expr_args!($id, $tt,) };
}

macro_rules! single {
    (A) => { 0 };
    ($id:ident) => { 0 };
    ($arg:tt) => { bang::expr_args!($arg,) };
}
macro_rules! repeated {
    ($($arg:tt)*) => { bang::expr_args!($($arg,)*) };
}
macro_rules! through_tt {
    ($arg:expr) => { (single!($arg), repeated!($arg $arg)) };
}

fn main() {
    assert_eq!(args!(A, B), 2);
    assert_eq!(args!(1, (2), [3], { 4 }, a::b, 6 + 7, other!(A, B)), 7);
    assert_eq!(forward!(A), 1);
    assert_eq!(forward!(1 + 2), 1);
    assert_eq!(forward!(args!(A, B)), 1);
    assert_eq!(composed!(a::b), 2);
    assert_eq!(through_tt!(A), (1, 2));
    assert_eq!(through_tt!(a::b), (1, 2));
    assert_eq!(through_tt!(if true { 1 } else { 2 }), (1, 2));
    assert_eq!(raw!(A 1), 0);
    assert_eq!(bang::expr_args!((A), B,), 0);
}
