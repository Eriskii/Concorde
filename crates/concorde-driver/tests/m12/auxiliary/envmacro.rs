//@ edition: 2021
// A proc macro that reads the compiler's environment (as rustc's runs in the compiler's process), and one that fails
// to build only when asked to (so its error path compiles).
#![feature(proc_macro_tracked_env)]
extern crate proc_macro;
use proc_macro::{Literal, TokenStream, TokenTree};

/// `env_or!(NAME, "default")`: the variable's value when the macro ran, else the default.
#[proc_macro]
pub fn env_or(input: TokenStream) -> TokenStream {
    let parts: Vec<TokenTree> = input.into_iter().collect();
    let name = parts[0].to_string();
    let value = proc_macro::tracked::env_var(&name).ok().or_else(|| std::env::var(&name).ok());
    let text = match value {
        Some(v) => Literal::string(&v),
        None => match &parts[2] {
            TokenTree::Literal(l) => l.clone(),
            _ => panic!("a default"),
        },
    };
    TokenTree::Literal(text).into()
}

/// `checked_div!(a, b)`: `a / b` for literals, a `compile_error!` when `b` is 0.
#[proc_macro]
pub fn checked_div(input: TokenStream) -> TokenStream {
    let n: Vec<i64> = input
        .into_iter()
        .filter_map(|t| if let TokenTree::Literal(l) = t { l.to_string().parse().ok() } else { None })
        .collect();
    if n[1] == 0 {
        return "compile_error!(\"division by zero\")".parse().unwrap();
    }
    TokenTree::Literal(Literal::i64_suffixed(n[0] / n[1])).into()
}
