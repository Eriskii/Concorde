// An interpolated `$e:expr` that is block-like (`if`, `match`, a block, `loop`, ..) ends a statement or a match arm's
// expression at the start of one, as rustc decides looking through the fragment's invisible delimiters
// (tests/ui parser/macro/statement-boundaries.rs): `{ $e |x| x }` is a statement and a closure, `X => $e | Y => ..`
// two arms. Other fragments keep their grouping: `$e * 2` with `$e` = `1 + 2` is 6.
#![allow(unused_braces, unreachable_patterns)]

#[derive(Copy, Clone, Debug)]
struct X;

impl std::ops::BitOr<X> for () {
    type Output = ();
    fn bitor(self, _: X) {
        println!("bitor");
    }
}

macro_rules! boundary {
    ($e:expr) => {{
        let f: fn(X) -> X = { $e |x| x };
        match X {
            X if false => $e | X if true => println!("second arm"),
            X => {}
        };
        f(X)
    }};
}

macro_rules! no_boundary {
    ($e:expr) => {{
        () = { $e | X };
        () = match X {
            X if true => $e | X,
            X => {}
        };
    }};
}

macro_rules! twice {
    ($e:expr) => {
        $e * 2
    };
}

macro_rules! method_after {
    ($e:expr) => {
        $e.to_string()
    };
}

fn main() {
    println!("{:?}", boundary!(if true {}));
    println!("{:?}", boundary!(match 1 { _ => {} }));
    println!("{:?}", boundary!({ () }));
    println!("{:?}", boundary!(loop { break; }));
    println!("{:?}", boundary!(if false {} else if true {} else {}));
    println!("{:?}", boundary!('a: { break 'a; }));
    no_boundary!(());
    println!("{}", twice!(1 + 2));
    println!("{}", twice!(if true { 3 } else { 4 }));
    println!("{}", method_after!(if true { 5 } else { 6 }));
    let v = vec![1, 2, 3];
    println!("{}", twice!(match v.len() { 3 => 10, _ => 0 }));
}
