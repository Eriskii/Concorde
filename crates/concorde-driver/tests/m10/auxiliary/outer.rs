//@ aux-build: inner.rs
// Re-exports: a whole crate (`pub extern crate`), a module, items under new names, a glob, enum variants.
pub extern crate inner;

pub use inner::deep;
pub use inner::deep::Token as Tok;
pub use inner::Mode::{self, *};
pub use inner::which as mode_name;

pub mod prelude {
    pub use crate::helpers::*;
    pub use inner::deep::depth;
}

mod helpers {
    pub fn helper() -> &'static str {
        "helper"
    }
    pub const ANSWER: u32 = 42;
}
