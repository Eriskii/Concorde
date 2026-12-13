//@ proc-macro: envmacro.rs
// A proc macro reading environment variables of the build (one set, one not) and computing at build time.
extern crate envmacro;
use envmacro::{checked_div, env_or};

fn main() {
    println!("{}", env_or!(CONCORDE_M12_UNSET_VARIABLE, "fallback"));
    println!("{}", env_or!(M12_SET, "unset") );
    println!("{}", checked_div!(84, 2));
}
