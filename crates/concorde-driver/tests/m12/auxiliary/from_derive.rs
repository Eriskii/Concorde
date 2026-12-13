//@ edition: 2021
// A derive named `From`, as derive_more's: for each variant of an enum with one unnamed field, `impl From<field type>`.
extern crate proc_macro;
use proc_macro::{Delimiter, TokenStream, TokenTree};

#[proc_macro_derive(From)]
pub fn from(input: TokenStream) -> TokenStream {
    let mut it = input.into_iter();
    let mut name = String::new();
    let mut body = None;
    while let Some(t) = it.next() {
        match t {
            TokenTree::Ident(i) if i.to_string() == "enum" => {
                if let Some(TokenTree::Ident(n)) = it.next() {
                    name = n.to_string();
                }
            }
            TokenTree::Group(g) if g.delimiter() == Delimiter::Brace => body = Some(g.stream()),
            _ => {}
        }
    }
    let mut out = String::new();
    let mut variant = None;
    for t in body.into_iter().flatten() {
        match t {
            TokenTree::Ident(i) => variant = Some(i.to_string()),
            TokenTree::Group(g) if g.delimiter() == Delimiter::Parenthesis => {
                let ty = g.stream().to_string();
                if let Some(v) = variant.take() {
                    out.push_str(&format!(
                        "impl ::core::convert::From<({ty})> for {name} {{ fn from(value: ({ty})) -> Self {{ {name}::{v}(value) }} }}\n"
                    ));
                }
            }
            _ => {}
        }
    }
    out.parse().unwrap()
}
