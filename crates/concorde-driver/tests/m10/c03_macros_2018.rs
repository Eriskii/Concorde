//@ edition: 2021
//@ aux-crate: macs=macs.rs
// 2018-style use of another crate's macros: by path (`macs::secret!`), imported with `use`, and through the extern
// prelude without `extern crate`.
use macs::{count, secret, twice_secret};

fn main() {
    println!("{} {}", macs::secret!(5), secret!(1));
    println!("{}", twice_secret!(6));
    println!("{}", count!(x y));
    let v = macs::vec_of_strings!["a", "b", "c"];
    println!("{}", v.join("-"));
}
