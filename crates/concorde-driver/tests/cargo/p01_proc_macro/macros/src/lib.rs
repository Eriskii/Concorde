//! A proc-macro crate of the workspace: a derive, an attribute and a function-like macro, written without `syn`.
extern crate proc_macro;
use proc_macro::{TokenStream, TokenTree};

fn name_after(input: TokenStream, keyword: &str) -> String {
    let mut it = input.into_iter();
    while let Some(t) = it.next() {
        if let TokenTree::Ident(i) = &t {
            if i.to_string() == keyword {
                return it.next().map(|t| t.to_string()).unwrap_or_default();
            }
        }
    }
    String::new()
}

/// `#[derive(Named)]`: `fn type_name() -> &'static str` with the struct's or enum's name.
#[proc_macro_derive(Named)]
pub fn named(input: TokenStream) -> TokenStream {
    let s = input.to_string();
    let kw = if s.contains("enum ") { "enum" } else { "struct" };
    let name = name_after(input, kw);
    format!("impl {name} {{ pub fn type_name() -> &'static str {{ {name:?} }} }}").parse().unwrap()
}

/// `#[logged]` on a fn: prints its name when called.
#[proc_macro_attribute]
pub fn logged(_: TokenStream, item: TokenStream) -> TokenStream {
    let name = name_after(item.clone(), "fn");
    let text = item.to_string();
    let brace = text.find('{').expect("a fn with a body");
    format!("{} {{ println!(\"call {name}\"); {}", &text[..brace], &text[brace + 1..]).parse().unwrap()
}

/// `squares!(n)`: an array of the first `n` squares.
#[proc_macro]
pub fn squares(input: TokenStream) -> TokenStream {
    let n: u64 = input.to_string().trim().parse().expect("a number");
    let items: Vec<String> = (1..=n).map(|i| (i * i).to_string()).collect();
    format!("[{}]", items.join(", ")).parse().unwrap()
}
