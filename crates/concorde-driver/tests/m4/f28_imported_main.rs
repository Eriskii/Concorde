// The entry point brought in by a `use` at the crate root (tests/ui entry-point/imported_main_from_inner_mod.rs): a
// renamed import from a group, beside a nested module's own `main` that is not the entry point.
mod app {
    pub mod start {
        pub fn run() {
            println!("run");
            super::super::helper::main();
        }
    }
}

mod helper {
    pub fn main() {
        println!("helper main, called");
    }
}

use self::app::{start::run as main};
