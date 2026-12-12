//@ editions: 2018 2021 2024
// Tails and `if let`s that come from macros: user macros (the crate's edition) and std's (2024: rustc takes the
// edition of the span, so `format!`'s block drops its arguments' temporaries at its end in every edition).
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
impl D {
    fn len(&self) -> usize {
        self.0.len()
    }
    fn opt(&self, some: bool) -> Option<usize> {
        if some { Some(self.0.len()) } else { None }
    }
}

macro_rules! tail_len {
    ($s:expr) => {{
        let _l = D("macro local");
        D($s).len()
    }};
}

macro_rules! if_let_len {
    ($s:expr, $some:expr) => {
        if let Some(n) = D($s).opt($some) {
            let _b = D("macro then local");
            n
        } else {
            println!("macro else");
            0
        }
    };
}

macro_rules! blk {
    ($e:expr) => {{ $e }};
}

fn show(s: String, d: &D) {
    println!("show {} {}", s, d.0);
}

fn main() {
    println!("std format in an argument");
    show(format!("{}", D("fmt temp").len()), &D("second arg"));
    println!("user block in an argument");
    show(blk!(D("blk temp").len().to_string()), &D("second arg 2"));
    println!("user macro tail");
    let n = tail_len!("macro tail temp");
    println!("n {}", n);
    println!("user macro tail in statement");
    println!("len {}", tail_len!("macro tail temp 2"));
    println!("user macro if let");
    let m = if_let_len!("macro scrutinee", true);
    println!("m {}", m);
    let m2 = if_let_len!("macro scrutinee 2", false);
    println!("m2 {}", m2);
    println!("std format");
    let s = format!("{}-{}", D("fmt a").len(), D("fmt b").len());
    println!("s {}", s);
    println!("std assert_eq");
    assert_eq!(D("assert lhs").len(), D("assert rhs").len() + 1);
    println!("std matches");
    let b = matches!(D("matches scrutinee").opt(true), Some(_));
    println!("b {}", b);
    println!("std dbg-free write");
    use std::fmt::Write;
    let mut out = String::new();
    write!(out, "{}", D("write arg").len()).unwrap();
    println!("out {}", out);
    println!("end");
}
