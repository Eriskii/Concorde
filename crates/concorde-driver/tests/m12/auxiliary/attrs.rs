//@ edition: 2021
// Attribute macros that rewrite the item they stand on, token by token.
extern crate proc_macro;
use proc_macro::{Delimiter, Group, Ident, TokenStream, TokenTree};

/// `#[trace]`: the fn's body gets a `println!` of the fn's name first (tokens made one by one).
#[proc_macro_attribute]
pub fn trace(args: TokenStream, item: TokenStream) -> TokenStream {
    assert!(args.is_empty());
    let mut trees: Vec<TokenTree> = item.into_iter().collect();
    let mut name = String::new();
    for w in trees.windows(2) {
        if let (TokenTree::Ident(f), TokenTree::Ident(n)) = (&w[0], &w[1]) {
            if f.to_string() == "fn" {
                name = n.to_string();
            }
        }
    }
    let body = match trees.pop() {
        Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Brace => g,
        _ => panic!("#[trace] wants a fn with a body"),
    };
    let msg: TokenStream = format!("println!(\"enter {name}\");").parse().unwrap();
    let mut inner = msg;
    inner.extend(body.stream());
    let mut g = Group::new(Delimiter::Brace, inner);
    g.set_span(body.span());
    trees.push(TokenTree::Group(g));
    trees.into_iter().collect()
}

/// `#[rename(new)]`: the fn is called `new` (its name replaced by an identifier with the call site's span).
#[proc_macro_attribute]
pub fn rename(args: TokenStream, item: TokenStream) -> TokenStream {
    let new = match args.into_iter().next() {
        Some(TokenTree::Ident(i)) => i.to_string(),
        _ => panic!("#[rename(name)]"),
    };
    let mut out = Vec::new();
    let mut after_fn = false;
    for t in item {
        match t {
            TokenTree::Ident(ref i) if after_fn => {
                out.push(TokenTree::Ident(Ident::new(&new, i.span())));
                after_fn = false;
            }
            TokenTree::Ident(ref i) if i.to_string() == "fn" => {
                after_fn = true;
                out.push(t);
            }
            t => out.push(t),
        }
    }
    out.into_iter().collect()
}

/// `#[twice]` on a statement-free fn returning a number: a second fn `<name>_twice` returning twice its value.
#[proc_macro_attribute]
pub fn twice(_: TokenStream, item: TokenStream) -> TokenStream {
    let text = item.to_string();
    let name = text.split_whitespace().skip_while(|w| *w != "fn").nth(1).unwrap().split('(').next().unwrap().to_string();
    let mut out = item.clone();
    let extra: TokenStream = format!("fn {name}_twice() -> i64 {{ 2 * {name}() as i64 }}").parse().unwrap();
    out.extend(extra);
    out
}
