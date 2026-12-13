//@ edition: 2021
//@ proc-macro: inner_pm.rs
//@ aux-build: pm_helper.rs
// A proc-macro crate that uses a proc macro itself (a derive on its own struct) and a library that does.
extern crate proc_macro;
extern crate pm_helper;
use proc_macro::TokenStream;

#[derive(inner_pm::FieldNames)]
struct Settings {
    width: u32,
    height: u32,
    title: String,
}

/// `settings_fields!()`: the field names its derives found, as a string literal.
#[proc_macro]
pub fn settings_fields(_: TokenStream) -> TokenStream {
    let _ = Settings { width: 0, height: 0, title: String::new() };
    format!("{:?}", format!("{} / {}", Settings::field_names().join(","), pm_helper::describe_options())).parse().unwrap()
}
