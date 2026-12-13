//@ proc-macro: describe.rs
// A derive reading its input token by token, its output parsed from text; several derives on one item, with builtin
// ones beside it.
extern crate describe;
use describe::Describe;

trait Describe {
    fn describe(&self) -> String;
}

#[derive(Describe, Clone, Debug, PartialEq)]
struct Point {
    x: i32,
    y: i32,
}

#[derive(Describe)]
struct Named {
    name: String,
    tags: Vec<String>,
    pub flag: bool,
    path: std::path::PathBuf,
}

#[derive(Describe, Default)]
struct Empty {}

fn main() {
    let p = Point { x: 1, y: -2 };
    println!("{}", p.describe());
    println!("{:?} {}", p.clone(), p == Point { x: 1, y: -2 });
    let n = Named { name: "a".into(), tags: vec!["t1".into(), "t2".into()], flag: true, path: "/tmp/x".into() };
    println!("{}", n.describe());
    println!("{}", Empty::default().describe());
}
