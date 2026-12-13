// Promoted constants of run-time functions are evaluated at compile time and placed once per content: `&0u8` twice is
// one address, as in rustc (tests/ui `mir/mir_raw_fat_ptr`), and nothing is stored when the reference is taken.
#![allow(ambiguous_wide_pointer_comparisons)]

trait Show {
    fn show(&self) -> String;
}

impl<T: std::fmt::Debug> Show for T {
    fn show(&self) -> String {
        format!("{:?}", self)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Point {
    x: i32,
    y: i32,
}

const ORIGIN: Point = Point { x: 0, y: 0 };
const TABLE: [u16; 5] = [10, 20, 30, 40, 50];
const NAMES: [&str; 3] = ["zero", "one", "two"];

struct Counted(i32);
impl Drop for Counted {
    fn drop(&mut self) {
        println!("drop Counted({})", self.0);
    }
}
const COUNTED: Counted = Counted(456);

fn double(x: i32) -> i32 {
    x * 2
}

fn same<T: ?Sized>(a: *const T, b: *const T) -> bool {
    a == b
}

fn by_param<const N: usize>() -> &'static usize {
    &N
}

fn table_entry(i: usize) -> &'static u16 {
    &TABLE[i]
}

fn main() {
    // Equal promoteds share an address; different ones do not.
    let a: *const dyn Show = &0u8;
    let b: *const dyn Show = &0u8;
    let c: *const dyn Show = &1u8;
    println!("&0u8 twice: {}, &0u8 and &1u8: {}", same(a, b), same(a, c));
    println!("{}", same(&ORIGIN as *const Point, &ORIGIN as *const Point));

    // Values with pointers: strings, slices, function pointers.
    let s: &&str = &"promoted";
    let names: &[&str; 3] = &NAMES;
    let f: &fn(i32) -> i32 = &(double as fn(i32) -> i32);
    println!("{} {:?} {}", s, names, f(21));
    let arr: &[(u8, &str)] = &[(1, "a"), (2, "bb"), (3, "ccc")];
    for (n, t) in arr {
        print!("{}:{} ", n, t.len());
    }
    println!();

    // Arithmetic of constants, a const parameter, an indexed constant array, a struct literal.
    let sum: &i64 = &(40 + 2);
    println!("{} {} {} {}", sum, by_param::<7>(), by_param::<9>(), table_entry(3));
    let p: &Point = &Point { x: 3, y: -4 };
    println!("{:?} {:?}", p, &ORIGIN);

    // A reference taken in a loop and in a closure is the same constant each time.
    let mut addrs = vec![];
    for _ in 0..3 {
        let r: &(u32, u32) = &(7, 8);
        addrs.push(r as *const (u32, u32) as usize);
    }
    println!("loop: {}", addrs.windows(2).all(|w| w[0] == w[1]));
    let get = || -> &'static [i32; 4] { &[1, 2, 3, 4] };
    println!("closure: {:?} {}", get(), same(get(), get()));
    println!("{}", (&5u64).show());
    // A field of a const that needs drop is not promoted: the temporary is dropped at the end of the statement.
    let r: &i32 = &COUNTED.0;
    println!("field {r}");
    assert_eq!(&COUNTED.0, &456);
    println!("end");
}
