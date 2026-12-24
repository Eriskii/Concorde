//! A library with thread-locals, generic code, and macros that call other macros of its own and of std by path.
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::fmt::Display;

thread_local! {
    static NEXT: Cell<u32> = const { Cell::new(1) };
    /// A second one, made at first use.
    pub static LOG: RefCell<Vec<String>> = RefCell::new(vec!["start".to_string()]);
}

pub fn next() -> u32 {
    NEXT.with(|n| n.replace(n.get() + 1))
}

pub fn count<T: Ord + Display>(items: impl IntoIterator<Item = T>) -> String {
    let mut m = BTreeMap::new();
    for i in items {
        *m.entry(i).or_insert(0) += 1;
    }
    m.iter().map(|(k, n)| format!("{k}:{n}")).collect::<Vec<_>>().join(" ")
}

pub mod hidden {
    pub use crate::inner_macro as renamed;
    pub mod deeper {
        pub use super::renamed;
    }
}

#[macro_export]
macro_rules! inner_macro {
    ($($e:expr),*) => { [$($crate::next() + $e),*] };
}

/// Calls the one above by the path of a re-export, and makes a thread-local for the caller.
#[macro_export]
macro_rules! numbered {
    ($name:ident, $($e:expr),+) => {
        ::std::thread_local!(static $name: [u32; 2] = $crate::hidden::deeper::renamed!($($e),+));
    };
}
