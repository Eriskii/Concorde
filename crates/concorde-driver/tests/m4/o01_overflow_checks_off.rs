// `o01_overflow_checks_on` without `-C overflow-checks`: an optimized build wraps, in the user crate's arithmetic and
// in std's.
//@ compile-flags: -C opt-level=3
#[path = "o01_mod/arith.rs"]
mod arith;

fn main() {
    arith::run();
}
