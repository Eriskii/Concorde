// `#[track_caller]` fns reached without a caller location: a fn pointer to one (and a vtable slot of a method that
// tracks where its trait declaration does not) is a shim passing the location of the definition (after attributes:
// the visibility or `fn`); a method whose trait declaration tracks gets the call site's location through the vtable.
use std::panic::Location;

type Loc = &'static Location<'static>;

#[track_caller]
fn plain() -> Loc {
    Location::caller()
}

#[inline]
#[track_caller]
pub fn with_attrs(x: u32) -> (u32, Loc) {
    (x + 1, Location::caller())
}

trait Tr {
    #[track_caller]
    fn declared(&self) -> Loc {
        Location::caller()
    }
    fn not_declared(&self) -> Loc;
}

struct S;
impl Tr for S {
    #[track_caller]
    fn not_declared(&self) -> Loc {
        Location::caller()
    }
}

fn show(l: Loc) {
    println!("{}:{}:{}", l.file(), l.line(), l.column());
}

fn main() {
    let f: fn() -> Loc = plain;
    show(f());
    let g: fn(u32) -> (u32, Loc) = with_attrs;
    let (v, l) = g(41);
    println!("{v}");
    show(l);
    show(plain());
    let d: &dyn Tr = &S;
    show(d.declared());
    show(d.not_declared());
    let add: fn(i32, i32) -> i32 = <i32 as std::ops::Add>::add;
    println!("{}", add(2, 3));
}
