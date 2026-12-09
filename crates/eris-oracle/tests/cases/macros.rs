// Expansion: macro_rules item generation, nesting, derives, builtins, cfg.
macro_rules! make_fn {
    ($name:ident, $v:expr) => {
        pub fn $name() -> u32 {
            $v
        }
    };
}

macro_rules! make_pair {
    ($a:ident, $b:ident) => {
        make_fn!($a, 1);
        make_fn!($b, 2);
    };
}

make_fn!(seven, 7);
make_pair!(one, two);

#[derive(Clone, Debug, PartialEq)]
pub struct Point<T> {
    pub x: T,
    pub y: T,
}

#[cfg(any())]
pub fn stripped() {}

#[cfg(all())]
pub fn kept() {}

fn main() {
    let p = Point { x: 1, y: 2 };
    println!("{:?} {}", p.clone(), seven() + one() + two());
}
