//@ edition: 2021
// The `Literal` API: constructors and their text, `from_str`, and the parts of literals the macro was given.
extern crate proc_macro;
use proc_macro::{Literal, TokenStream, TokenTree};

/// `literal_texts!()`: a `&[&str]` of the texts of literals made by the constructors.
#[proc_macro]
pub fn literal_texts(_: TokenStream) -> TokenStream {
    let lits = vec![
        Literal::u8_suffixed(7),
        Literal::i64_unsuffixed(-42),
        Literal::f64_suffixed(1.5),
        Literal::f32_unsuffixed(2.0),
        Literal::string("tab\there \"quoted\" \\ back"),
        Literal::character('\''),
        Literal::character('é'),
        Literal::byte_string(b"bytes\x00\xff"),
        Literal::byte_character(b'\n'),
        Literal::usize_suffixed(1 << 40),
        "1_000u32".parse::<Literal>().unwrap(),
        "r#\"raw\"#".parse::<Literal>().unwrap(),
        "-3.5e2f64".parse::<Literal>().unwrap(),
    ];
    let texts: Vec<String> = lits.iter().map(|l| format!("{:?}", l.to_string())).collect();
    format!("&[{}]", texts.join(", ")).parse().unwrap()
}

/// `literal_values!()`: the same literals as values, in a tuple.
#[proc_macro]
pub fn literal_values(_: TokenStream) -> TokenStream {
    let lits: Vec<TokenTree> = vec![
        Literal::u8_suffixed(7).into(),
        Literal::i64_unsuffixed(-42).into(),
        Literal::f64_suffixed(1.5).into(),
        Literal::string("tab\there").into(),
        Literal::character('é').into(),
        Literal::byte_string(b"ab").into(),
    ];
    let mut out = TokenStream::new();
    let mut first = true;
    for l in lits {
        if !first {
            out.extend([TokenTree::Punct(proc_macro::Punct::new(',', proc_macro::Spacing::Alone))]);
        }
        first = false;
        out.extend([l]);
    }
    TokenTree::Group(proc_macro::Group::new(proc_macro::Delimiter::Parenthesis, out)).into()
}

/// `literal_kinds!(..)`: the `to_string` of each literal of the input, as a string literal.
#[proc_macro]
pub fn literal_kinds(input: TokenStream) -> TokenStream {
    let mut v = Vec::new();
    for t in input {
        if let TokenTree::Literal(l) = t {
            v.push(l.to_string());
        }
    }
    TokenTree::Literal(Literal::string(&v.join(" | "))).into()
}
