//@ aux-build: outer.rs
//@ aux-build: inner.rs
// `pub use` re-exports of another crate's items, renamed and by glob, a crate re-exported with `pub extern crate`, and
// the same item reached through both crates.
extern crate outer;
extern crate inner;

use outer::prelude::*;

fn main() {
    println!("{}", outer::deep::depth());
    println!("{}", outer::inner::deep::depth());
    let t = outer::Tok(7);
    let u: inner::deep::Token = t;
    println!("{}", u.0);
    println!("{} {}", outer::mode_name(&outer::Fast), outer::mode_name(&outer::Mode::Slow));
    println!("{}", inner::which(&outer::Slow));
    println!("{} {} {}", helper(), ANSWER, depth());
}
