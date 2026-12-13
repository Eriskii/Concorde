//@ proc-macro: order.rs
//@ edition: 2021
// The order of expansion around proc macros: an attribute macro goes before what its item holds (a macro call and a
// derive inside it never expand on their own), macros a derive's output defines are used after it in items and bodies,
// and a function-like macro's output uses std's macros.
use order::{keep, make_consts, replace_with_pick, MakeMacros};

macro_rules! make_pick {
    () => {
        #[macro_export]
        macro_rules! pick {
            () => {
                "from the call inside the module"
            };
        }
    };
}

#[replace_with_pick]
mod picked {
    make_pick!();
}

#[keep(A)]
#[derive(Debug, Clone, PartialEq)]
struct Point {
    x: i32,
    y: i32,
}

#[keep(B)]
mod inner {
    pub fn twice(v: i32) -> i32 {
        v * 2
    }
    #[derive(Debug)]
    pub struct Wrapped(pub i32);
}

#[derive(MakeMacros)]
struct Widget;

impl_hello_widget!();

make_consts!(alpha beta gamma);

fn main() {
    println!("{}", pick!());
    let p = Point { x: 1, y: 2 };
    println!("{:?} {} {}", p.clone(), p == Point { x: 1, y: 2 }, KEPT_TOKENS_A);
    println!("{} {:?} {}", inner::twice(21), inner::Wrapped(5), KEPT_TOKENS_B);
    println!("{} {}", name_of_widget!(), Widget::hello());
    println!("{:?} {:?} {:?}", ALPHA, BETA, GAMMA);
}
