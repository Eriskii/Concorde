// An `impl Trait` in an associated-type binding of an argument-position `impl Trait` is a synthetic parameter of its
// own (clap_lex's `insert(.., items: impl IntoIterator<Item = impl Into<OsString>>)`): it stayed an error type.
use std::ffi::OsString;
use std::fmt::Display;

fn insert(items: impl IntoIterator<Item = impl Into<OsString>>) -> Vec<OsString> {
    items.into_iter().map(Into::into).collect()
}

fn show(xs: impl IntoIterator<Item = impl Display>, sep: impl AsRef<str>) -> String {
    let mut s = String::new();
    for (i, x) in xs.into_iter().enumerate() {
        if i > 0 {
            s.push_str(sep.as_ref());
        }
        s.push_str(&x.to_string());
    }
    s
}

struct Cmd { args: Vec<OsString> }
impl Cmd {
    fn args(mut self, a: impl IntoIterator<Item = impl Into<OsString>>) -> Self {
        self.args.extend(a.into_iter().map(|x| x.into()));
        self
    }
}

fn main() {
    println!("{:?}", insert(["a", "b"]));
    println!("{:?}", insert(vec![String::from("c")]));
    println!("{}", show([1, 2, 3], ", "));
    println!("{}", show(vec!["x", "y"], String::from("-")));
    let c = Cmd { args: vec![] }.args(["p", "q"]).args(vec![OsString::from("r")]);
    println!("{:?}", c.args);
}
