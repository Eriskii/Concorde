//@ compile-flags: -C debug_assertions=yes
// A `#![no_std]` crate under test (libtest links std itself), `cfg(test)` items, and `debug_assert!` in a test.
#![no_std]

#[cfg(test)]
fn only_in_tests() -> u8 {
    5
}

#[cfg(not(test))]
fn only_in_tests() -> u8 {
    0
}

#[test]
fn cfg_test_is_set() {
    assert_eq!(only_in_tests(), 5);
}

#[test]
#[should_panic(expected = "debug")]
fn debug_assertions_on() {
    debug_assert!(only_in_tests() == 0, "debug assertion");
}

#[cfg(test)]
mod tests {
    #[test]
    fn in_cfg_test_module() {
        let a = [1u8, 2, 3];
        assert_eq!(a.iter().map(|&x| x as u32).sum::<u32>(), 6);
    }
}
