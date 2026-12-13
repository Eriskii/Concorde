//@ edition: 2021
// Attribute macros on statements and expressions in bodies (rustc: `stmt_expr_attributes`, `proc_macro_hygiene`).
extern crate proc_macro;
use proc_macro::{Delimiter, Group, Punct, Spacing, TokenStream, TokenTree};

/// `#[double] let x = <expr>;`: the initializer doubled.
#[proc_macro_attribute]
pub fn double(_: TokenStream, item: TokenStream) -> TokenStream {
    let text = item.to_string();
    let (head, init) = text.split_once('=').expect("`let .. = ..;`");
    let init = init.trim().trim_end_matches(';');
    format!("{head}= ({init}) * 2;").parse().unwrap()
}

/// `#[skip]`: the statement is gone (whatever it holds is never expanded).
#[proc_macro_attribute]
pub fn skip(_: TokenStream, _item: TokenStream) -> TokenStream {
    TokenStream::new()
}

/// `#[negate] <expr>`: `-(<expr>)`, tokens made one by one.
#[proc_macro_attribute]
pub fn negate(_: TokenStream, item: TokenStream) -> TokenStream {
    let mut out = TokenStream::new();
    out.extend([TokenTree::Punct(Punct::new('-', Spacing::Alone))]);
    out.extend([TokenTree::Group(Group::new(Delimiter::Parenthesis, item))]);
    out
}

/// `#[show]` on a statement: the statement, then a `println!` of its text.
#[proc_macro_attribute]
pub fn show(_: TokenStream, item: TokenStream) -> TokenStream {
    let text = item.to_string();
    let mut out = item;
    out.extend(format!("println!(\"ran: {{}}\", {text:?});").parse::<TokenStream>().unwrap());
    out
}
