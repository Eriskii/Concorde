//@ edition: 2021
// Spans: `Span::mixed_site()` locals are the macro's own (as `macro_rules!`'s), `Span::call_site()` ones the caller's.
extern crate proc_macro;
use proc_macro::{Span, TokenStream, TokenTree};

fn respan(ts: TokenStream, span: Span) -> TokenStream {
    ts.into_iter()
        .map(|mut t| {
            if let TokenTree::Group(g) = &t {
                let mut g2 = proc_macro::Group::new(g.delimiter(), respan(g.stream(), span));
                g2.set_span(span);
                return TokenTree::Group(g2);
            }
            t.set_span(span);
            t
        })
        .collect()
}

/// `mixed_let!(v)`: `let x = v;` with mixed-site spans: the caller's `x` is not shadowed.
#[proc_macro]
pub fn mixed_let(input: TokenStream) -> TokenStream {
    let ts: TokenStream = format!("let x = {};", input).parse().unwrap();
    respan(ts, Span::mixed_site())
}

/// `call_let!(v)`: the same with call-site spans: the caller's `x` is shadowed.
#[proc_macro]
pub fn call_let(input: TokenStream) -> TokenStream {
    let ts: TokenStream = format!("let x = {};", input).parse().unwrap();
    respan(ts, Span::call_site())
}

/// `mixed_use!()`: reads `x` with a mixed-site span (the macro's own `x`, if it made one).
#[proc_macro]
pub fn mixed_counter(_: TokenStream) -> TokenStream {
    let ts: TokenStream = "{ let x = 7; x * 2 }".parse().unwrap();
    respan(ts, Span::mixed_site())
}
