use logos::Logos;

#[derive(Logos, Debug, PartialEq)]
#[logos(skip r"[ \t\n\f]+")]
enum Tok<'a> {
    #[token("fn")]
    Fn,
    #[token("let")]
    Let,
    #[token("->")]
    Arrow,
    #[token("(")]
    LParen,
    #[token(")")]
    RParen,
    #[token("{")]
    LBrace,
    #[token("}")]
    RBrace,
    #[token("=")]
    Eq,
    #[token("+")]
    Plus,
    #[token(";")]
    Semi,
    #[regex(r"[a-zA-Z_][a-zA-Z0-9_]*")]
    Ident(&'a str),
    #[regex(r"[0-9]+", |lex| lex.slice().parse::<i64>().ok())]
    Int(i64),
    #[regex(r#""([^"\\]|\\.)*""#, |lex| &lex.slice()[1..lex.slice().len()-1])]
    Str(&'a str),
}

fn main() {
    let src = r#"fn add(a b) -> i64 { let msg = "hello"; a + b + 42 }"#;
    let mut lex = Tok::lexer(src);
    let mut count = 0usize;
    while let Some(tok) = lex.next() {
        let span = lex.span();
        println!("{count}: {tok:?} @ {}..{}", span.start, span.end);
        count += 1;
    }
    println!("total={count}");
}
