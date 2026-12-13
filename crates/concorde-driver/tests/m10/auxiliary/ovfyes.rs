//@ edition: 2021
//@ compile-flags: -C overflow-checks=yes
// A library built with overflow checks: std's `#[rustc_inherit_overflow_checks]` code it instantiates panics on
// overflow.
#![crate_type = "lib"]
#![feature(new_range_api, step_trait)]

use std::range::RangeFromIter;

pub fn next(iter: &mut RangeFromIter<u8>) -> u8 {
    iter.next().unwrap()
}

pub fn sum(v: &[u8]) -> u8 {
    v.iter().copied().sum()
}

pub fn step(x: u8) -> u8 {
    std::iter::Step::forward(x, 1)
}
