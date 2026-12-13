// Nested `format_args!` are flattened as rustc's ast lowering does (`flatten_format_args`, then `inline_literals`):
// `todo!("x")` is `panic!("not yet implemented: {}", format_args!("x"))`, one literal, so its payload is a `&str`;
// a nested call's arguments take its place in evaluation order; a call two placeholders name is not flattened.
use std::panic;

fn payload(f: fn()) -> String {
    let e = panic::catch_unwind(f).unwrap_err();
    if let Some(s) = e.downcast_ref::<&str>() {
        format!("&str {s:?}")
    } else if let Some(s) = e.downcast_ref::<String>() {
        format!("String {s:?}")
    } else {
        "other".into()
    }
}

fn tick(log: &mut Vec<u32>, n: u32) -> u32 {
    log.push(n);
    n
}

fn main() {
    panic::set_hook(Box::new(|_| {}));
    println!("{}", payload(|| todo!("later")));
    println!("{}", payload(|| todo!()));
    println!("{}", payload(|| unimplemented!("not {}", "yet")));
    println!("{}", payload(|| unreachable!("never {}", 5)));
    println!("{}", payload(|| {
        let x = 3;
        unreachable!("x = {}", x)
    }));
    println!("{}", payload(|| panic!("{} {:?}", format_args!("a{}", 1), format_args!("b"))));
    let n = 7;
    println!(
        "[{:>8}] [{}] [{:?}]",
        format_args!("{n}"),
        format_args!("{}-{}", format_args!("{}", 1), 2),
        format_args!("q\n")
    );
    println!("{:?}", format_args!("x {}", format_args!("y")).as_str());
    println!("{:?}", format_args!("x {} {0}", format_args!("y")).as_str());
    println!("{:?}", format_args!("{}", &(format_args!("z"))).as_str());
    let mut log = vec![];
    let s = format!(
        "{} {} {}",
        tick(&mut log, 1),
        format_args!("{}{}", tick(&mut log, 2), tick(&mut log, 3)),
        tick(&mut log, 4)
    );
    println!("{s} {log:?}");
    let w = 5;
    println!("{}", format!("<{:w$}|{}>", 1, format_args!("{:>w$}", 2)));
}
