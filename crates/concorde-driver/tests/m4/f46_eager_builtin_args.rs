// Builtins whose arguments rustc expands first: `concat!(foo!(), "bar")` with `foo!()` a user macro (it failed: "expected
// a literal, found a call to `foo!`"), `concat_bytes!` (not implemented), a doc comment matched by `#[$m:meta]` as the
// `#[doc = r".."]` it stands for (no arm matched: doc comments were skipped), `trace_macros!` / `log_syntax!` (not
// implemented) and `#[cfg(version(..))]` on items (the loader stripped them as unknown predicates).
#![feature(concat_bytes, trace_macros, log_syntax, cfg_version)]

macro_rules! inner {
    () => {
        "foo"
    };
}

macro_rules! outer {
    () => {
        inner!()
    };
}

macro_rules! num {
    ($n:literal) => {
        $n
    };
}

macro_rules! doc_of {
    ($x:expr, #[$y:meta]) => {
        ($x, stringify!($y))
    };
}

#[cfg(version("1.50"))]
const SINCE_1_50: bool = true;
#[cfg(not(version("1.50")))]
const SINCE_1_50: bool = false;
#[cfg(not(version("999.0")))]
const BEFORE_999: bool = true;

trace_macros!(false);
log_syntax!();

fn main() {
    println!("{}", concat!(outer!(), "bar", num!(7), '!'));
    println!("{}", concat!("x", inner!()).len());
    let b: &[u8] = concat_bytes!(b'A', b"BC", [68, b'E', 70], [b'G'; 1], [72; 2], [73u8; 3], [65; 0]);
    println!("{:?}", b);
    println!("{:?}", concat_bytes!(concat_bytes!(b"AB", b"CD"), concat_bytes!(b"EF")));
    println!("{}", concat_bytes!().len());
    let (a, d) = doc_of! {
        1,
        /// Two quote marks: [""]
    };
    println!("{a} {d}");
    let (_, d) = doc_of!(2, #[inline]);
    println!("{d}");
    trace_macros!(false);
    log_syntax!();
    let t = (trace_macros!(false), log_syntax!());
    println!("{:?} {} {}", t, SINCE_1_50, BEFORE_999);
}
