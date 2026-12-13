//@ edition: 2021
//@ compile-flags: -C metadata=v1
// One of two proc-macro crates named `twin` (two versions of one crate, as Cargo builds them, `-C metadata` apart).
extern crate proc_macro;
use proc_macro::TokenStream;

fn version() -> &'static str {
    "1.0"
}

/// `version!()`: the crate's version, as a string literal.
#[proc_macro]
pub fn version_of_twin(_: TokenStream) -> TokenStream {
    format!("{:?}", version()).parse().unwrap()
}

/// `#[derive(Versioned)]`: `fn twin_version() -> &'static str` naming this version.
#[proc_macro_derive(Versioned)]
pub fn versioned(input: TokenStream) -> TokenStream {
    let name = input.into_iter().skip_while(|t| t.to_string() != "struct").nth(1).unwrap().to_string();
    format!("impl {name} {{ fn twin_version() -> &'static str {{ \"{name} from twin {}\" }} }}", version())
        .parse()
        .unwrap()
}
