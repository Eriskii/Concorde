// Float-to-integer `as` in const evaluation saturates at the target's width (`f32::INFINITY as i8` was -128: the
// interpreter's 64-bit conversion clamped at `2^63 - 1` as an `f64`, which is `2^63`, and wrapped), and a module
// file's `extern crate test;` links libtest (tests/ui `numbers-arithmetic/saturating-float-casts.rs`).
#![feature(test)]

#[path = "f68_mod/imp.rs"]
mod imp;

fn main() {
    imp::run();
}
