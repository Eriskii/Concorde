//@ proc-macro: spans.rs
//@ edition: 2021
// `Span::parent` / `Span::source` of tokens written in the source, passed through a `macro_rules!` (`tt`: they keep
// their span), written in a `macro_rules!` body (one and two expansions deep), and made by the proc macro itself.
use spans::{made_here, where_from};

macro_rules! inner {
    ($e:tt) => {
        where_from!(from_inner $e)
    };
}

macro_rules! outer {
    () => {
        inner!(from_outer)
    };
}

fn main() {
    println!("{}", where_from!(direct tokens));
    println!("{}", inner!(arg));
    println!("{}", outer!());
    println!("{}", made_here!());
}
