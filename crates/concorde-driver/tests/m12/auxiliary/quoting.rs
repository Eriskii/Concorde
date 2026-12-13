//@ edition: 2021
// `proc_macro::quote!`: interpolation, repetition with and without a separator, nested groups, `$$`.
#![feature(proc_macro_quote)]
extern crate proc_macro;
use proc_macro::{quote, Ident, Literal, Span, TokenStream, TokenTree};

/// `getters!(Name: a b c)`: a struct `Name` of `u32` fields and a getter per field.
#[proc_macro]
pub fn getters(input: TokenStream) -> TokenStream {
    let mut it = input.into_iter();
    let name = match it.next() {
        Some(TokenTree::Ident(i)) => i,
        _ => panic!("a name first"),
    };
    let _colon = it.next();
    let fields: Vec<Ident> = it.filter_map(|t| if let TokenTree::Ident(i) = t { Some(i) } else { None }).collect();
    let getters: Vec<Ident> = fields.iter().map(|f| Ident::new(&format!("get_{f}"), Span::call_site())).collect();
    let values: Vec<Literal> = (0..fields.len()).map(|i| Literal::u32_unsuffixed(i as u32 * 10)).collect();
    let fields2 = fields.clone();
    // Names the caller uses get the call site's span (`quote!`'s own tokens have the def site's).
    let new = Ident::new("new", Span::call_site());
    quote! {
        struct $name { $($fields: u32),* }
        impl $name {
            fn $new() -> Self { $name { $($fields2: $values,)* } }
            $(fn $getters(&self) -> u32 { self.$fields })*
        }
    }
}

/// `dollar!(name)`: a `macro_rules! name` written with `$$`.
#[proc_macro]
pub fn dollar(input: TokenStream) -> TokenStream {
    let name = input.into_iter().next().unwrap();
    quote!(macro_rules! $name { ($$e:expr) => { 2 * $$e }; })
}

/// `quoted_text!(..)`: the text of what `quote!` makes of a fixed stream.
#[proc_macro]
pub fn quoted_text(_: TokenStream) -> TokenStream {
    let n = Literal::i32_suffixed(-5);
    let s = quote!(let x: [u8; 3] = [1, 2, 3]; if a >= $n { b::c(&x[..]) } else { 'l: loop { break 'l; } });
    TokenTree::Literal(Literal::string(&s.to_string())).into()
}
