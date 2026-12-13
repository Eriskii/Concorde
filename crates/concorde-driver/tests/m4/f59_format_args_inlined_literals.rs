// `format_args!` inlines a literal argument of a plain `{}` into its template (rustc's `inline_literals`): a string
// literal or an integer literal that fits its type, through parentheses and `&`; an argument no other placeholder uses
// is dropped. Visible through `Arguments::as_str` and so the panic payload: `panic!("x {}", 5)` panics with the
// `&'static str` "x 5" (it was a `String`).
use std::panic::catch_unwind;
fn kind(r: std::thread::Result<()>) -> String {
    let e = r.unwrap_err();
    if let Some(s) = e.downcast_ref::<&str>() { format!("&str {s:?}") }
    else if let Some(s) = e.downcast_ref::<String>() { format!("String {s:?}") } else { "other".into() }
}
fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    println!("{}", kind(catch_unwind(|| { panic!("x {}", 5); })));
    println!("{}", kind(catch_unwind(|| { panic!("x {} {}", "a", 7u8); })));
    println!("{}", kind(catch_unwind(|| { panic!("x {:?}", "a"); })));
    println!("{}", kind(catch_unwind(|| { panic!("x {0} {0:?}", "a"); })));
    println!("{}", kind(catch_unwind(|| { panic!("x {:>4}", 5); })));
    println!("{}", kind(catch_unwind(|| { let v = 3; panic!("x {} {v} {}", (&1), 0x10); })));
    println!("{}", kind(catch_unwind(|| { assert!(false, "a {}", 300u32 as u8); })));
    println!("{}", kind(catch_unwind(|| { assert!(false, "b {} {}", 1i8, 128u8); })));
    println!("{:?}", format_args!("a {} {}", 1, "b").as_str());
    println!("{:?}", format_args!("a {}", 'c').as_str());
    println!("{:?}", format_args!("{}", 2147483647).as_str());
    println!("{:?}", format_args!("{}{}", "\u{41}\n", r#"raw"#).as_str());
    println!("{:?}", format_args!("{} {}", 1, 1.5).as_str());
    println!("{}", format!("{} {} {:?}", 1, "two", 3));
}
