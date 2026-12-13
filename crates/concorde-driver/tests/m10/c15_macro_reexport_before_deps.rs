//@ edition: 2021
//@ aux-crate: macreexp=macreexp.rs
// A macro path into a crate (`krate::name!`, `$crate::name!`) is that crate's own macro, then what its `use`s bring
// in, and only then a dependency's exported macro: `futures::join!` resolved to core's `join!` (the dependencies'
// exports, std first), and futures-util's `$crate::join_internal!` to core's internal helper ("no rules expected
// this token").
fn main() {
    let t = macreexp::join!(1, 2, 3);
    println!("{:?} {}", t, macreexp::check!(5));
    println!("{}", matches!(Some(3), Some(_)));
}
