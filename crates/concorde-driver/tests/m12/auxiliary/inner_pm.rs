//@ edition: 2021
// A derive that proc-macro crates use themselves (`outer_pm.rs`, and the library `pm_helper.rs` it uses).
extern crate proc_macro;
use proc_macro::{TokenStream, TokenTree};

/// `#[derive(FieldNames)]` on a struct with named fields: `fn field_names() -> Vec<&'static str>`.
#[proc_macro_derive(FieldNames)]
pub fn field_names(input: TokenStream) -> TokenStream {
    let trees: Vec<TokenTree> = input.into_iter().collect();
    let pos = trees.iter().position(|t| t.to_string() == "struct").unwrap();
    let name = trees[pos + 1].to_string();
    let mut names = vec![];
    if let Some(TokenTree::Group(g)) = trees.last() {
        let inner: Vec<TokenTree> = g.stream().into_iter().collect();
        for w in inner.windows(2) {
            if let (TokenTree::Ident(i), TokenTree::Punct(p)) = (&w[0], &w[1]) {
                if p.as_char() == ':' && i.to_string() != "pub" {
                    names.push(format!("{:?}", i.to_string()));
                }
            }
        }
    }
    format!("impl {name} {{ pub fn field_names() -> Vec<&'static str> {{ vec![{}] }} }}", names.join(", ")).parse().unwrap()
}
