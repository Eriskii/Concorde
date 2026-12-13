//@ edition: 2021
// Function-like macros building their output from token trees: literals, identifiers, groups.
extern crate proc_macro;
use proc_macro::{Delimiter, Group, Ident, Literal, Punct, Spacing, Span, TokenStream, TokenTree};

/// `squares!(1, 2, 3)` is `[1u64, 4u64, 9u64]`.
#[proc_macro]
pub fn squares(input: TokenStream) -> TokenStream {
    let mut items = Vec::new();
    for t in input {
        if let TokenTree::Literal(l) = t {
            let n: u64 = l.to_string().parse().unwrap();
            if !items.is_empty() {
                items.push(TokenTree::Punct(Punct::new(',', Spacing::Alone)));
            }
            items.push(TokenTree::Literal(Literal::u64_suffixed(n * n)));
        }
    }
    TokenTree::Group(Group::new(Delimiter::Bracket, items.into_iter().collect())).into()
}

/// `join_idents!(a b c)` is the identifier `a_b_c` (with the call site's span).
#[proc_macro]
pub fn join_idents(input: TokenStream) -> TokenStream {
    let parts: Vec<String> = input.into_iter().map(|t| t.to_string()).collect();
    TokenTree::Ident(Ident::new(&parts.join("_"), Span::call_site())).into()
}

/// `count_trees!(..)` is the number of token trees of its input, nested groups counted once, as a `usize`.
#[proc_macro]
pub fn count_trees(input: TokenStream) -> TokenStream {
    TokenTree::Literal(Literal::usize_unsuffixed(input.into_iter().count())).into()
}

/// `stringify_all!(..)` is a string literal of its input's `to_string()`.
#[proc_macro]
pub fn stringify_all(input: TokenStream) -> TokenStream {
    TokenTree::Literal(Literal::string(&input.to_string())).into()
}

/// `recollected!(..)`: the same after the input was taken apart and collected again (operators lose their joint
/// spacing to `Alone` where rustc's internal tokens had `JointHidden`).
#[proc_macro]
pub fn recollected(input: TokenStream) -> TokenStream {
    let s: TokenStream = input.into_iter().collect();
    TokenTree::Literal(Literal::string(&s.to_string())).into()
}
