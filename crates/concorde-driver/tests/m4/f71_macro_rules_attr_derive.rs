// `macro_rules!` attribute and derive rules (`macro_attr`, `macro_derive`): `attr(args) {body} => ..` and
// `derive() {body} => ..` rules beside `!` rules, attributes and derives that resolve to them (by name in textual
// scope, by `crate::` path to an exported one), an attribute's output replacing its item (in a module, in an impl,
// and in a body, where it is statements), a derive's output following it (after the builtin derives of the same list),
// an attribute's output holding further attributes, and the item handed over without the attribute or the derive
// (tests/ui `macros/macro-rules-attr*.rs`, `macro-rules-derive.rs`: the definitions failed to compile before).
#![feature(macro_attr, macro_derive)]

#[macro_export]
macro_rules! twice {
    attr($name:ident) { fn $orig:ident() -> $t:ty { $e:expr } } => {
        fn $orig() -> $t { $e }
        fn $name() -> $t { 2 * $e }
    };
    ($e:expr) => { 2 * $e };
}

macro_rules! Describe {
    derive() { $(#[$m:meta])* $v:vis struct $name:ident { $($f:ident : $t:ty),* $(,)? } } => {
        impl $name {
            fn describe() -> String {
                let mut s = String::from(stringify!($name));
                $( s.push_str(concat!(" ", stringify!($f), ":", stringify!($t))); )*
                s
            }
        }
    };
    derive() { $(#[$m:meta])* $v:vis enum $name:ident { $($var:ident),* $(,)? } } => {
        impl $name {
            fn describe() -> String {
                [stringify!($name), $(stringify!($var)),*].join("|")
            }
        }
    };
}

macro_rules! show {
    attr($($a:tt)*) { $($item:tt)* } => {
        println!("show({}) on {}", stringify!($($a)*), stringify!($($item)*));
        $($item)*
    };
}

macro_rules! Count {
    derive() { $($item:tt)* } => {
        println!("Count sees {} tokens", 0 $(+ { let _ = stringify!($item); 1 })*);
    };
}

macro_rules! wrap {
    attr() { struct $n:ident; } => {
        println!("wrap {}", stringify!($n));
        #[wrap(inner)]
        struct $n;
    };
    attr(inner) { struct $n:ident; } => {
        println!("wrap(inner) {}", stringify!($n));
        struct $n;
        impl $n {
            fn hello(&self) -> &'static str {
                "hello"
            }
        }
    };
}

#[twice(doubled)]
fn base() -> i32 {
    21
}

#[derive(Debug, Describe, Clone)]
struct Point {
    x: i32,
    y: i32,
}

#[derive(Describe)]
enum Shape {
    Circle,
    Square,
}

struct Calc;

impl Calc {
    #[crate::twice(more)]
    fn value() -> u8 {
        5
    }
}

fn main() {
    println!("{} {}", base(), doubled());
    println!("{} {}", Calc::value(), Calc::more());
    println!("{}", twice!(4));
    let p = Point { x: 1, y: 2 };
    println!("{:?} {:?}", p.clone(), Point::describe());
    println!("{}", Shape::describe());
    let _ = (Shape::Circle, Shape::Square);

    println!("before");
    #[show(a, b = 3)]
    #[derive(Clone, Copy)]
    struct Local(u8);
    let l = Local(7);
    let m = l;
    println!("{} {}", l.0, m.0);

    #[derive(Debug, Count, Count)]
    enum Mode {
        On,
        Off,
    }
    println!("{:?} {:?}", Mode::On, Mode::Off);

    #[wrap]
    struct W;
    println!("{}", W.hello());

    #[cfg_attr(all(), show(cfg))]
    fn inner() -> u8 {
        9
    }
    println!("inner {}", inner());
    println!("after");
}
