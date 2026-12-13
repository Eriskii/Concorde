//@ run-flags: --list
// `--list`: the tests and benchmarks, sorted by name, with the counts after them; nothing runs.
#![feature(test)]
extern crate test;

#[test]
fn b_test() {
    panic!("not run");
}

#[test]
#[ignore]
fn a_test() {}

#[bench]
fn c_bench(b: &mut test::Bencher) {
    b.iter(|| 1 + 1);
}

mod m {
    #[test]
    fn nested() {}
}
