//@ edition: 2021
// proc_macro's `quote!` with nested repetitions: the inner `quote_into_iter` is on a `RepInterp<&[u8; 2]>` (tests/ui
// `proc-macro/quote/basic.rs`, `test_array`, `test_nested_fancy_repetition`).
#![feature(proc_macro_quote)]
extern crate proc_macro;
use proc_macro::*;

#[proc_macro]
pub fn nested_text(_: TokenStream) -> TokenStream {
    let array_of_array: [[u8; 2]; 2] = [[1, 2], [3, 4]];
    let a = quote!($($($array_of_array)*)*);
    let nested = vec![vec!['a', 'b', 'c'], vec!['x', 'y', 'z']];
    let b = quote! { $( $($nested)* ),* };
    let text = format!("{a} | {b}");
    TokenTree::from(Literal::string(&text)).into()
}
