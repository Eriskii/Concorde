// `als.join(&sep)` with `sep: String`: the method's obligation `[String]: Join<?S>` selects `Join<&str>` before the
// argument coerces (rustc selects pending obligations first), also when the element type is decided only in phase 1
// (`vec!["p", "q"]`); clap's `HelpTemplate::spec_vals` formatted a `Vec<String>`.
fn plural(n: usize) -> &'static str { if n == 1 { "" } else { "es" } }
fn main() {
    let sep = String::from(", ");
    let mut als = Vec::new();
    let short = ['a', 'b'].iter().map(|c| format!("-{c}"));
    als.extend(short);
    let long = ["xx", "yy"].iter().filter(|s| s.len() == 2).map(|s| format!("--{s}"));
    als.extend(long);
    if !als.is_empty() {
        let p = plural(als.len());
        let als = als.join(&sep);
        println!("[alias{p}: {als}]");
    }
    let v: Vec<Vec<u8>> = vec![vec![1, 2], vec![3]];
    println!("{:?} {:?}", v.join(&0u8), v.concat());
    let w = vec!["p", "q"];
    let dash = String::from("-");
    println!("{}", w.join(&dash));
}
