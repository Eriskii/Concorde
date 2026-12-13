//@ edition: 2021
// A `#![no_std]` library used by a std program: `core` paths only, a `alloc`-free API.
#![no_std]

use core::fmt;

pub struct Hex(pub u32);

impl fmt::Display for Hex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "0x{:x}", self.0)
    }
}

pub fn checked_sum(xs: &[u32]) -> Option<u32> {
    let mut s: u32 = 0;
    for &x in xs {
        s = s.checked_add(x)?;
    }
    Some(s)
}

pub fn name() -> &'static str {
    core::any::type_name::<Hex>()
}
