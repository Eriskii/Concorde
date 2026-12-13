use regex_syntax::ast::parse::Parser as AstParser;
use regex_syntax::hir::Hir;
use regex_syntax::Parser;

fn main() {
    for pat in [r"a+b*", r"(?i)hello\s+world", r"[a-z&&[^aeiou]]{2,3}", r"(\d{4})-(\d{2})", r"\bfoo|bar\b", r"[[:alpha:]]"] {
        let ast = AstParser::new().parse(pat).unwrap();
        let hir: Hir = Parser::new().parse(pat).unwrap();
        println!("{pat}: ast_ok={} hir={} groups={}", ast.span().end.offset, hir, hir.properties().explicit_captures_len());
        println!("  minlen={:?} maxlen={:?} literal={}", hir.properties().minimum_len(), hir.properties().maximum_len(), hir.properties().is_literal());
    }
    for bad in [r"a{2,1}", r"(unclosed", r"\p{Nope}"] {
        match Parser::new().parse(bad) {
            Ok(h) => println!("{bad}: ok {h}"),
            Err(e) => println!("{bad}: error\n{e}"),
        }
    }
    println!("{}", regex_syntax::escape("a.b*c"));
}
