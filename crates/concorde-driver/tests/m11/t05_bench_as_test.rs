// `#[bench]` fns run once as tests when the binary is not run with `--bench`, through `test::Bencher`, also when they
// return a `Result`; `test::black_box` keeps the work.
#![feature(test)]
extern crate test;

use test::Bencher;

#[bench]
fn sum_bench(b: &mut Bencher) {
    let v: Vec<u64> = (0..100).collect();
    b.iter(|| test::black_box(v.iter().sum::<u64>()));
}

#[bench]
fn result_bench(b: &mut Bencher) -> Result<(), std::num::ParseIntError> {
    b.iter(|| 3 * 3);
    let _: u8 = "7".parse()?;
    Ok(())
}

#[test]
fn plain() {
    assert_eq!(test::black_box(5) * 2, 10);
}
