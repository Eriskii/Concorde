//@ proc-macro: quoting.rs
// `proc_macro::quote!` in the macro crate (a builtin of the compiler, as in rustc): its interpolations, repetitions
// and `$$`, and what its output prints as.
extern crate quoting;
use quoting::{dollar, getters, quoted_text};

getters!(Config: width height depth);
dollar!(twice);

fn main() {
    let c = Config::new();
    println!("{} {} {}", c.get_width(), c.get_height(), c.get_depth());
    println!("{}", twice!(21));
    println!("{}", quoted_text!());
}
