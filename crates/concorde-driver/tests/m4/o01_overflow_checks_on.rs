// An optimized build with `-C overflow-checks=on`: the user crate's arithmetic and std's
// `#[rustc_inherit_overflow_checks]` functions (`Sum`, `Product`, `abs`, `pow`, `Add::add`, ranges) panic on overflow,
// although the rest of std has no such checks in an optimized build (`Cx::std_ovf`). Without the flag:
// `o01_overflow_checks_off`.
//@ compile-flags: -C opt-level=3 -C overflow-checks=on
#[path = "o01_mod/arith.rs"]
mod arith;

fn main() {
    arith::run();
}
