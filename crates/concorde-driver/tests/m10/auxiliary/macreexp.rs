//@ edition: 2021
//@ aux-build: macinner.rs
// `pub use` of another crate's macros under names core also exports, and a macro of this crate that calls one by
// `$crate::` (futures' `pub use futures_util::join;`, futures-util's `$crate::join_internal!` through `pub use
// futures_macro::join_internal;`).
extern crate macinner;
pub use macinner::{join, matches};
#[macro_export]
macro_rules! check {
    ($e:expr) => {
        $crate::matches!($e)
    };
}
