use winnow::ascii::{alpha1, dec_int, multispace0};
use winnow::combinator::{alt, delimited, preceded, separated, separated_pair};
use winnow::prelude::*;

#[derive(Debug, PartialEq)]
enum Val<'a> {
    Int(i64),
    Ident(&'a str),
    List(Vec<Val<'a>>),
}

fn ws<'a, O>(inner: impl Parser<&'a str, O, winnow::error::ErrMode<winnow::error::ContextError>>) -> impl Parser<&'a str, O, winnow::error::ErrMode<winnow::error::ContextError>> {
    delimited(multispace0, inner, multispace0)
}

fn parse_val<'a>(input: &mut &'a str) -> ModalResult<Val<'a>> {
    ws(alt((
        delimited('[', separated(0.., parse_val, ','), ']').map(Val::List),
        dec_int::<&str, i64, _>.map(Val::Int),
        alpha1.map(Val::Ident),
    )))
    .parse_next(input)
}

fn parse_pair<'a>(input: &mut &'a str) -> ModalResult<(&'a str, Val<'a>)> {
    separated_pair(ws(alpha1), '=', parse_val).parse_next(input)
}

fn parse_doc<'a>(input: &mut &'a str) -> ModalResult<Vec<(&'a str, Val<'a>)>> {
    separated(0.., parse_pair, preceded(multispace0, ';')).parse_next(input)
}

fn main() {
    let mut src = "alpha = 42 ; beta = [1, -2, gamma, [3, 4]] ; delta = hello";
    let items = parse_doc.parse_next(&mut src).expect("parse ok");
    for (k, v) in &items {
        println!("{k} => {v:?}");
    }
    println!("rem={src:?} count={}", items.len());
}
