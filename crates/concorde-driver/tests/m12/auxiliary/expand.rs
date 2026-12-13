//@ edition: 2021
// `TokenStream::expand_expr` (rustc: `proc_macro_expand`): what the compiler makes of an expression's macro calls.
#![feature(proc_macro_expand)]
extern crate proc_macro;
use proc_macro::{TokenStream, TokenTree};

/// `expanded!(expr; expr; ..)`: each expression expanded by the compiler, as a string: the literal it gave, or `error`.
#[proc_macro]
pub fn expanded(input: TokenStream) -> TokenStream {
    let mut parts = vec![];
    let mut cur = TokenStream::new();
    let mut flush = |cur: &mut TokenStream| {
        let e = std::mem::take(cur);
        parts.push(match e.expand_expr() {
            Ok(t) => t.to_string(),
            Err(_) => "error".to_string(),
        });
    };
    for t in input {
        match &t {
            TokenTree::Punct(p) if p.as_char() == ';' => flush(&mut cur),
            _ => cur.extend([t]),
        }
    }
    if !cur.is_empty() {
        flush(&mut cur);
    }
    format!("{:?}", parts.join(" | ")).parse().unwrap()
}
