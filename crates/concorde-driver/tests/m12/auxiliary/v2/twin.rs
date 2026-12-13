//@ edition: 2021
//@ compile-flags: -C metadata=v2
// The other `twin` (`v1/twin.rs`): the same names, other outputs.
extern crate proc_macro;
use proc_macro::TokenStream;

fn version() -> &'static str {
    "2.0"
}

/// `version!()`: the crate's version, as a string literal.
#[proc_macro]
pub fn version_of_twin(_: TokenStream) -> TokenStream {
    format!("{:?}", version()).parse().unwrap()
}

/// `#[derive(Versioned)]`: an associated const naming this version (another shape than 1.0's fn).
#[proc_macro_derive(Versioned)]
pub fn versioned(input: TokenStream) -> TokenStream {
    let name = input.into_iter().skip_while(|t| t.to_string() != "struct").nth(1).unwrap().to_string();
    format!("impl {name} {{ const TWIN_VERSION: &'static str = \"{name} from twin {}\"; }}", version())
        .parse()
        .unwrap()
}
