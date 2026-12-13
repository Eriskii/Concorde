// Line endings in literals (tests/ui `lexer/crlf-in-byte-string-literal.rs`,
// `lexer-crlf-line-endings-string-literal-doc-comment.rs`): this file has CRLF line endings, which rustc reads as LF,
// so a string literal spanning lines holds `\n`, raw or not, and `\` before a CRLF continues the line. Failed before
// with `\r\n` in the literals (and a byte string of the wrong length).

/// A doc comment that ends in CRLF.
fn main() {
    let s = "string
literal";
    let r = r"raw
string";
    let b = b"byte
string";
    let rb = br"raw byte
string";
    let c = "continued \
             line";
    let e = b"\
             ";
    println!("{:?} {:?} {:?} {:?} {:?} {:?}", s, r, b, rb, c, e);
    assert_eq!(b"", b"\
    ");
    assert_eq!(b"\n", b"
");
    println!("{} {}", s.len(), concat!("a
b").len());
}
