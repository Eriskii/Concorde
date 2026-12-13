//@ proc-macro: from_derive.rs
//@ edition: 2021
// A derive imported by `use` shadows what a bare name finds otherwise: `use from_derive::From;` then `#[derive(From)]`
// is the proc macro's, not core's unstable builtin `From` derive (`core::from::From`, in no prelude). The expander took
// core's, so the enum got no `From` impls (derive_more's `From` in the cargo corpus's p06_derive_more).
extern crate from_derive;
use from_derive::From;

#[derive(Debug, From)]
enum Ev {
    Key(char),
    Num(u32),
}

fn main() {
    for e in [Ev::from('q'), Ev::from(7u32), Ev::Key('z')] {
        println!("{e:?}");
    }
}
