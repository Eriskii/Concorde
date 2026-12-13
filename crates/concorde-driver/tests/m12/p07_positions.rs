//@ proc-macro: bang.rs
//@ proc-macro: describe.rs
//@ proc-macro: attrs.rs
// Proc macros inside function bodies: a derive on a struct declared in a block, an attribute on a nested fn, function-
// like calls in expression and statement position and inside `macro_rules!` output.
extern crate attrs;
extern crate bang;
extern crate describe;

trait Describe {
    fn describe(&self) -> String;
}

macro_rules! via_rules {
    ($($t:tt)*) => {
        bang::stringify_all!(start $($t)* end)
    };
}

fn main() {
    #[derive(describe::Describe)]
    struct Local {
        a: u8,
    }
    println!("{}", Local { a: 3 }.describe());
    #[attrs::trace]
    fn nested() -> u8 {
        9
    }
    println!("{}", nested());
    let total: u64 = bang::squares!(4, 5).iter().sum();
    println!("{}", total);
    println!("{}", via_rules!(a + b, [c]));
    if bang::count_trees!(x y z) == 3 {
        println!("three");
    }
}
