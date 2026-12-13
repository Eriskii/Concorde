// An array literal checked without an expected type (a `let` without a type, a method receiver, a `for` iterator, a
// `match` scrutinee) coerces its elements to a fresh element type in order, like `if` arms (rustc's `CoerceMany`), so
// a method call on an element sees the element type at once: `s.len()` with `s = &a[0]` was
// `ExactSizeIterator::len` of `&_` (the elements waited for an expectation that never came).
use std::fmt::Debug;

fn one() -> u32 {
    1
}
fn two() -> u32 {
    2
}

fn main() {
    let a = ["ab", "c"];
    let s = &a[0];
    println!("{}", s.len());
    for s in a.iter() {
        println!("{} {}", s.len(), s.to_uppercase());
    }
    let r = &["xyz", "w"];
    println!("{}", r[0].len() + r.len());
    let owned = String::from("owned");
    // A later `&String` deref-coerces to the first element's `&str`; a first `&String` meets a later `&str` as `&str`.
    let m = ["lit", &owned];
    let n = [&owned, "lit"];
    println!("{} {} {}", m[1].len(), n[0].len(), n.iter().map(|x| x.len()).sum::<usize>());
    // Fn items meet as a fn pointer.
    let fs = [one, two];
    println!("{}", fs.iter().map(|f| f()).sum::<u32>());
    // A later box unsizes to the first element's object type.
    let bs = [Box::new(1u8) as Box<dyn Debug>, Box::new("two")];
    println!("{:?}", bs);
    match [&a[1], "d"] {
        [x, y] => println!("{} {}", x.len(), y.is_empty()),
    }
    for w in [&owned, "q"] {
        println!("{}", w.chars().rev().collect::<String>());
    }
    let words = ["alpha", "be", "gamma"].iter().map(|w| w.len()).collect::<Vec<_>>();
    println!("{:?}", words);
}
