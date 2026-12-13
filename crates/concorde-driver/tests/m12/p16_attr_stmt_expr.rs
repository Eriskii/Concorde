//@ proc-macro: stmt_attrs.rs
//@ edition: 2021
// Attribute macros on statements (a `let`, a macro statement, an expression statement, a block's tail) and on
// expressions: each replaces what it stands on, before anything inside it expands.
#![feature(stmt_expr_attributes, proc_macro_hygiene)]
use stmt_attrs::{double, negate, show, skip};

fn tail() -> i32 {
    #[negate]
    40 + 2
}

fn main() {
    #[double]
    let x = 21;
    println!("{x}");
    #[skip]
    println!("never printed");
    #[skip]
    {
        not_a_macro_anywhere!();
    }
    let y = #[negate] 5;
    let z: i32 = {
        #[show]
        let w = y * 2;
        w + 1
    };
    println!("{y} {z} {}", tail());
    #[show]
    println!("{}", x + 1);
}
