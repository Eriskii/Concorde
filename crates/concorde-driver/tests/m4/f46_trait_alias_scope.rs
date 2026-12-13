// A trait alias in scope brings the traits it names into scope for method calls and paths (TYPES.md rule 326).
#![feature(trait_alias)]

mod inner {
    pub trait Foo {
        fn foo(&self) -> &'static str;
    }
    pub struct Qux;
    impl Foo for Qux {
        fn foo(&self) -> &'static str {
            "Qux::foo"
        }
    }
    pub trait Bar = Foo;
}

mod two {
    pub trait A {
        fn foo() -> u32;
    }
    impl A for u8 {
        fn foo() -> u32 {
            8
        }
    }
}

use inner::{Bar, Qux};

trait Two = two::A;

fn main() {
    let q = Qux;
    println!("{}", q.foo());
    println!("{}", u8::foo());
}
