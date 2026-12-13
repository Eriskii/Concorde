// A `#[derive]` written before an attribute macro on the same item (rustc's order: the derives expand first, on the
// item with the attribute still on it, and the attribute's input lacks them). The `macro_rules!` attribute here
// prints its input and emits the item twice under two names: with the derive left in its input (as before) the
// copy got the derived impls too, and `stringify!` showed the `#[derive(..)]`.
#![feature(macro_attr)]

macro_rules! twice {
    attr() ($(#[$m:meta])* struct $name:ident { $($f:ident: $t:ty),* }) => {
        $(#[$m])* struct $name { $($f: $t),* }
        struct Copy2 { $($f: $t),* }
        fn input() -> &'static str { stringify!($(#[$m])* struct $name { $($f: $t),* }) }
    };
}

#[derive(Debug, Clone, PartialEq)]
#[twice]
struct S {
    a: i32,
    b: u8
}

trait Named {
    fn name(&self) -> &'static str {
        "plain"
    }
}

impl<T: Clone> Named for T {
    fn name(&self) -> &'static str {
        "clone"
    }
}

impl Named for Copy2 {}

fn main() {
    let s = S { a: 1, b: 2 };
    println!("{:?} {}", s.clone(), s == S { a: 1, b: 2 });
    let c = Copy2 { a: 3, b: 4 };
    println!("{} {} {}", c.a + c.b as i32, c.name(), s.name());
    println!("{}", input());
}
