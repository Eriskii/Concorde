// libtest is a sysroot crate a program links by `extern crate test` (for `test::black_box`): it is compiled with the
// program when the program names it. (`extern crate libc` works the same way, but rustc itself finds two candidates
// for it in this toolchain's sysroot, so only the tests/ui sweep checks it.)
#![feature(test)]
extern crate test;

use test::black_box;

fn main() {
    println!("{}", black_box(41) + 1);
    let v = black_box(vec![1u8, 2, 3]);
    println!("{:?}", v);
}
