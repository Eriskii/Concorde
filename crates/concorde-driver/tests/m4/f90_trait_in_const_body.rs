// A trait declared in a const's body is in scope in the items beside it (displaydoc's `const _: () = { trait
// DisplayToDisplayDoc { .. } impl Display for E { .. } }` calls `a.__displaydoc_display()` in the impl): "method not found".
use std::fmt;
pub enum K {
    A { a: u8, b: &'static str },
    B,
}
const _: () = {
    trait DisplayToDisplayDoc {
        fn __displaydoc_display(&self) -> Self;
    }
    impl<T: ::core::fmt::Display> DisplayToDisplayDoc for &T {
        fn __displaydoc_display(&self) -> Self {
            self
        }
    }
    extern crate std;
    trait PathToDisplayDoc {
        fn __displaydoc_display(&self) -> std::path::Display<'_>;
    }
    impl PathToDisplayDoc for std::path::Path {
        fn __displaydoc_display(&self) -> std::path::Display<'_> {
            self.display()
        }
    }
    impl fmt::Display for K {
        fn fmt(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
            match self {
                Self::A { a, b } => write!(formatter, "first {} and {}", a.__displaydoc_display(), b.__displaydoc_display()),
                Self::B => formatter.write_str("second"),
            }
        }
    }
};
fn main() {
    println!("{} / {}", K::A { a: 3, b: "x" }, K::B);
}
