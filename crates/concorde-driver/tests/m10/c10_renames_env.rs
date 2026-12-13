//@ edition: 2021
//@ rustc-env: CONCORDE_M10_PROGRAM=from-the-program-build
//@ aux-build: macs.rs
//@ aux-build: envd.rs
// Another crate's macros imported under new names (`use .. as ..`, a re-export in a module), and each crate's
// compile-time environment its own.
extern crate envd;
extern crate macs;

use macs::secret as hidden;

mod m {
    pub use macs::count as how_many;
}

fn main() {
    println!("{} {}", hidden!(2), m::how_many!(a b c));
    println!("{} {:?}", envd::lib_var(), envd::program_var());
    println!("{:?} {:?}", option_env!("CONCORDE_M10_PROGRAM"), option_env!("CONCORDE_M10_LIB"));
}
