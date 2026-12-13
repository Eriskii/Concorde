//@ edition: 2021
// A derive with a helper attribute, which prints the item it was given (configured: `cfg`-false fields gone,
// `cfg_attr` applied, the `derive` attribute itself left out).
extern crate proc_macro;
use proc_macro::{Delimiter, Literal, TokenStream, TokenTree};

#[proc_macro_derive(FieldList, attributes(skip))]
pub fn field_list(input: TokenStream) -> TokenStream {
    let text = input.to_string();
    let mut name = String::new();
    let mut fields = Vec::new();
    let mut it = input.into_iter().peekable();
    while let Some(t) = it.next() {
        match t {
            TokenTree::Ident(i) if i.to_string() == "struct" => {
                if let Some(TokenTree::Ident(n)) = it.next() {
                    name = n.to_string();
                }
            }
            TokenTree::Group(g) if g.delimiter() == Delimiter::Brace => {
                let mut skip = false;
                let mut toks = g.stream().into_iter().peekable();
                while let Some(t) = toks.next() {
                    match t {
                        TokenTree::Punct(p) if p.as_char() == '#' => {
                            if let Some(TokenTree::Group(a)) = toks.next() {
                                skip |= a.stream().to_string() == "skip";
                            }
                        }
                        TokenTree::Ident(i) => {
                            if let Some(TokenTree::Punct(p)) = toks.peek() {
                                if p.as_char() == ':' {
                                    if !skip {
                                        fields.push(i.to_string());
                                    }
                                    skip = false;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    let list: Vec<String> = fields.iter().map(|f| format!("{f:?}")).collect();
    format!(
        "impl {name} {{ fn field_list() -> Vec<&'static str> {{ vec![{}] }} fn input() -> &'static str {{ {} }} }}",
        list.join(", "),
        Literal::string(&text)
    )
    .parse()
    .unwrap()
}
