//@ edition: 2021
// proc_macro's `quote!` reached three ways: through `use proc_macro::*;` (tests/ui `proc-macro/quote/basic.rs`,
// `cond_plugin.rs`), by its path, and through a `use` inside a fn body.
#![feature(proc_macro_quote)]
extern crate proc_macro;
use proc_macro::*;

#[proc_macro]
pub fn by_glob(input: TokenStream) -> TokenStream {
    let n = input.into_iter().count() as u32;
    let lit = Literal::u32_unsuffixed(n);
    // Names the caller uses get the call site's span (`quote!`'s own tokens have the def site's).
    let name = Ident::new("glob_count", Span::call_site());
    quote!(fn $name() -> u32 { $lit })
}

#[proc_macro]
pub fn by_path(_: TokenStream) -> TokenStream {
    let name = Ident::new("path_made", Span::call_site());
    proc_macro::quote!(fn $name() -> &'static str { "path" })
}

#[proc_macro]
pub fn in_body(_: TokenStream) -> TokenStream {
    use proc_macro::quote as q;
    let items: Vec<TokenStream> = (1..=3u32).map(|i| { let l = Literal::u32_unsuffixed(i); q!($l) }).collect();
    let name = Ident::new("body_sum", Span::call_site());
    q!(fn $name() -> u32 { 0 $(+ $items)* })
}
