//@ edition: 2021
// Proc macros whose outputs other expansions depend on: the order of expansion shows in what the program prints.
extern crate proc_macro;
use proc_macro::{Delimiter, TokenStream, TokenTree};

/// `#[replace_with_pick]` on a module: its content is replaced by an exported `pick!` that says so (whatever the
/// module held, which never expands).
#[proc_macro_attribute]
pub fn replace_with_pick(_: TokenStream, item: TokenStream) -> TokenStream {
    let mut out = Vec::new();
    for t in item {
        match t {
            TokenTree::Group(g) if g.delimiter() == Delimiter::Brace => {
                let body: TokenStream =
                    "#[macro_export] macro_rules! pick { () => { \"from the attribute\" } }".parse().unwrap();
                out.push(TokenTree::Group(proc_macro::Group::new(Delimiter::Brace, body)));
            }
            t => out.push(t),
        }
    }
    out.into_iter().collect()
}

/// `#[keep]`: the item as it is, after counting its tokens into `KEPT_TOKENS_<n>` (a derive on it runs on the output).
#[proc_macro_attribute]
pub fn keep(args: TokenStream, item: TokenStream) -> TokenStream {
    fn count(s: TokenStream) -> usize {
        s.into_iter()
            .map(|t| match t {
                TokenTree::Group(g) => 2 + count(g.stream()),
                _ => 1,
            })
            .sum()
    }
    let n = args.to_string();
    let k = count(item.clone());
    let mut out: TokenStream = format!("pub const KEPT_TOKENS_{n}: usize = {k};").parse().unwrap();
    out.extend(item);
    out
}

/// `#[derive(MakeMacros)]` on `struct Name`: `name_of_<name>!()` (the name as a string) and `impl_hello_<name>!()`
/// (an inherent `hello`), macros the program uses after the struct, in items and in bodies.
#[proc_macro_derive(MakeMacros)]
pub fn make_macros(input: TokenStream) -> TokenStream {
    let mut name = String::new();
    let mut it = input.into_iter();
    while let Some(t) = it.next() {
        if let TokenTree::Ident(i) = &t {
            if i.to_string() == "struct" {
                name = it.next().unwrap().to_string();
                break;
            }
        }
    }
    let lower = name.to_lowercase();
    format!(
        "macro_rules! name_of_{lower} {{ () => {{ \"{name}\" }} }}
         macro_rules! impl_hello_{lower} {{ () => {{ impl {name} {{ fn hello() -> String {{ format!(\"hello from {{}}\", name_of_{lower}!()) }} }} }} }}"
    )
    .parse()
    .unwrap()
}

/// `make_consts!(a b c)`: `const A: usize = 0; ..` numbered in order, each through `std`'s `stringify!`.
#[proc_macro]
pub fn make_consts(input: TokenStream) -> TokenStream {
    let mut s = String::new();
    for (i, t) in input.into_iter().enumerate() {
        let n = t.to_string().to_uppercase();
        s.push_str(&format!("const {n}: (usize, &str) = ({i}, stringify!({n}));"));
    }
    s.parse().unwrap()
}
