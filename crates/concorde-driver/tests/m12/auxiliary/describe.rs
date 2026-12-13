//@ edition: 2021
// A derive that reads its item by iterating the tokens (no `syn`) and writes `impl Describe` as text.
extern crate proc_macro;
use proc_macro::{Delimiter, Spacing, TokenStream, TokenTree};

/// The field names of a struct body: an identifier before a `:` that is not part of `::`, outside `<..>`.
fn fields(body: TokenStream) -> Vec<String> {
    let mut out = Vec::new();
    let mut prev: Option<String> = None;
    let mut depth = 0i32;
    let mut joint_colon = false;
    for t in body {
        let mut colon_joint = false;
        match &t {
            TokenTree::Punct(p) if p.as_char() == '<' => depth += 1,
            TokenTree::Punct(p) if p.as_char() == '>' => depth -= 1,
            TokenTree::Punct(p) if p.as_char() == ':' => {
                if !joint_colon && p.spacing() == Spacing::Alone && depth == 0 {
                    if let Some(f) = prev.take() {
                        out.push(f);
                    }
                }
                colon_joint = p.spacing() == Spacing::Joint;
            }
            TokenTree::Punct(p) if p.as_char() == ',' && depth == 0 => prev = None,
            TokenTree::Ident(i) if depth == 0 => prev = Some(i.to_string()),
            _ => {}
        }
        joint_colon = colon_joint;
    }
    out
}

#[proc_macro_derive(Describe)]
pub fn describe(input: TokenStream) -> TokenStream {
    let mut name = String::new();
    let mut names = Vec::new();
    let mut it = input.into_iter();
    while let Some(t) = it.next() {
        match t {
            TokenTree::Ident(i) if i.to_string() == "struct" => {
                if let Some(TokenTree::Ident(n)) = it.next() {
                    name = n.to_string();
                }
            }
            TokenTree::Group(g) if g.delimiter() == Delimiter::Brace => names = fields(g.stream()),
            _ => {}
        }
    }
    let parts: Vec<String> = names.iter().map(|f| format!("{f}: {{:?}}")).collect();
    let args: String = names.iter().map(|f| format!(", self.{f}")).collect();
    let code = format!(
        "impl Describe for {name} {{ fn describe(&self) -> String {{ format!(\"{name} {{{{ {} }}}}\"{args}) }} }}",
        parts.join(", ")
    );
    code.parse().unwrap()
}
