//@ edition: 2021
// `Span::parent` and `Span::source`: where the tokens a macro gets were written, through the expansions they went
// through.
#![feature(proc_macro_span)]
extern crate proc_macro;
use proc_macro::{Span, TokenStream};

fn at(s: Span) -> String {
    format!("{}:{}", s.line(), s.column())
}

/// `where_from!(tokens..)`: each token with its line and column, its parent's (or `-`) and its source's, as a string.
#[proc_macro]
pub fn where_from(input: TokenStream) -> TokenStream {
    let mut parts = vec![];
    for t in input {
        let s = t.span();
        let parent = s.parent().map_or("-".to_string(), at);
        let grand = s.parent().and_then(|p| p.parent()).map_or("-".to_string(), at);
        parts.push(format!("{t} at {} parent {parent} grandparent {grand} source {}", at(s), at(s.source())));
    }
    format!("{:?}", parts.join("; ")).parse().unwrap()
}

/// `made_here!()`: tokens of the macro's own (`Span::mixed_site()`), whose parent is this invocation.
#[proc_macro]
pub fn made_here(_: TokenStream) -> TokenStream {
    let s = Span::mixed_site();
    let parent = s.parent().map_or("-".to_string(), at);
    format!("{:?}", format!("mixed site parent {parent} source {}", at(s.source()))).parse().unwrap()
}
