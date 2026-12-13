//@ proc-macro: expand.rs
//@ edition: 2021
// `TokenStream::expand_expr`: builtin macros, a `macro_rules!` macro that expands to another call, a literal as it is,
// a negative number, and what is not a literal (an error).
use expand::expanded;

macro_rules! greeting {
    () => {
        concat!("hello", ", ", stringify!(world))
    };
}

fn main() {
    println!("{}", expanded!(concat!("a", 1, 'b', true); greeting!(); "plain"; -5; 1 + 2; stringify!(x + y)));
}
