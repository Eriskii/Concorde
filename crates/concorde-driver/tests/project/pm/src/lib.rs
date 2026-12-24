//! One macro of each kind, without other crates.
use proc_macro::{TokenStream, TokenTree};
use std::cell::Cell;

thread_local!(static CALLS: Cell<u32> = const { Cell::new(0) });

/// `#[derive(FieldNames)]`: `Type::FIELDS`, the names of the fields.
#[proc_macro_derive(FieldNames)]
pub fn field_names(item: TokenStream) -> TokenStream {
    let mut tokens = item.into_iter().skip_while(|t| t.to_string() != "struct").skip(1);
    let name = tokens.next().expect("a name");
    let Some(TokenTree::Group(fields)) = tokens.next() else { panic!("a struct with fields") };
    let all: Vec<TokenTree> = fields.stream().into_iter().collect();
    let names = all.windows(2).filter(|w| w[1].to_string() == ":").map(|w| format!("{:?}, ", w[0].to_string()));
    format!("impl {name} {{ pub const FIELDS: &[&str] = &[{}]; }}", names.collect::<String>()).parse().unwrap()
}

/// `#[twice]`: the function runs twice.
#[proc_macro_attribute]
pub fn twice(_: TokenStream, item: TokenStream) -> TokenStream {
    let mut tokens: Vec<TokenTree> = item.into_iter().collect();
    let body = tokens.pop().expect("a body");
    let head: TokenStream = tokens.into_iter().collect();
    format!("{head} {{ {body} {body} }}").parse().unwrap()
}

/// `count!(..)`: how many tokens, and how often it was called.
#[proc_macro]
pub fn count(input: TokenStream) -> TokenStream {
    CALLS.set(CALLS.get() + 1);
    format!("({}, {} > 0)", input.into_iter().count(), CALLS.get()).parse().unwrap()
}
