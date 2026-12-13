// A module declared in a fn body is a scope of its own (syn's `custom_keyword!` inside thiserror's
// `fn parse_error_attribute() { mod kw { .. } }`): the paths in its items' signatures resolved in the fn's module, so
// `-> transparent` was an error type, and `kw::transparent`'s span field was "not found".
#![allow(non_camel_case_types, dead_code)]
pub mod private {
    pub type Span = u32;
    pub trait IntoSpans<S> { fn into_spans(self) -> S; }
    impl IntoSpans<u32> for u32 { fn into_spans(self) -> u32 { self + 1 } }
    pub enum TokenMarker {}
    impl<S> IntoSpans<S> for TokenMarker { fn into_spans(self) -> S { match self {} } }
}
pub trait Token { fn peek(c: &str) -> bool; fn display() -> &'static str; }
pub trait Peek { type Token: Token; }
impl<F: Copy + FnOnce(private::TokenMarker) -> T, T: Token> Peek for F { type Token = T; }

pub fn peek<T: Peek>(_t: T, c: &str) -> bool { T::Token::peek(c) }

macro_rules! custom_keyword {
    ($ident:ident) => {
        pub struct $ident { pub span: $crate::private::Span }
        pub fn $ident<__S: $crate::private::IntoSpans<$crate::private::Span>>(span: __S) -> $ident {
            $ident { span: $crate::private::IntoSpans::into_spans(span) }
        }
        const _: () = {
            impl $crate::Token for $ident {
                fn peek(c: &str) -> bool { c == stringify!($ident) }
                fn display() -> &'static str { concat!("`", stringify!($ident), "`") }
            }
        };
    };
}

fn parse(s: &str) -> &'static str {
    mod kw {
        custom_keyword!(transparent);
        custom_keyword!(fmt);
    }
    if peek(kw::transparent, s) {
        let k = kw::transparent(5u32);
        println!("span {}", k.span);
        "transparent"
    } else if peek(kw::fmt, s) {
        "fmt"
    } else {
        "other"
    }
}

mod top {
    custom_keyword!(plain);
}

fn main() {
    println!("{} {} {}", parse("transparent"), parse("fmt"), parse("x"));
    println!("{}", peek(top::plain, "plain"));
}
