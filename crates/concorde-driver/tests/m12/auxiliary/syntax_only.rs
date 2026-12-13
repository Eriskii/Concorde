//@ edition: 2021
// An attribute macro that takes syntax only a macro may take (`unsafe mod`, a module whose file is not there) and
// makes something else of it.
extern crate proc_macro;
use proc_macro::{TokenStream, TokenTree};

fn names(s: TokenStream, out: &mut Vec<String>) {
    let mut after_mod = false;
    for t in s {
        match t {
            TokenTree::Ident(i) if after_mod => {
                out.push(i.to_string());
                after_mod = false;
            }
            TokenTree::Ident(i) => after_mod = i.to_string() == "mod",
            TokenTree::Group(g) => names(g.stream(), out),
            _ => after_mod = false,
        }
    }
}

/// `#[module_names]` on a module: `const MODULES: &str` listing the modules it declares (itself first), and nothing
/// else.
#[proc_macro_attribute]
pub fn module_names(_: TokenStream, item: TokenStream) -> TokenStream {
    let mut out = vec![];
    names(item, &mut out);
    format!("const MODULES: &str = {:?};", out.join(" ")).parse().unwrap()
}
