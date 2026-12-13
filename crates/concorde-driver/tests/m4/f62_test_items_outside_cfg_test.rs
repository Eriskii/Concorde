// `#[test]` and `#[bench]` fns are removed outside `cfg(test)` (rustc's `expand_test_or_bench`): num-bigint's and clap's
// `#[test]` fns call items only `cfg(test)` declares.
#[cfg(test)]
fn only_in_tests() -> u32 { 1 }

#[test]
fn a_test() {
    assert_eq!(only_in_tests(), 1);
}

#[cfg_attr(not(test), allow(dead_code))]
fn helper() -> u32 { 7 }

mod inner {
    #[test]
    fn nested() { super::only_in_tests(); }
}

fn main() {
    println!("{}", helper());
}
