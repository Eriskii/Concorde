// A method that takes `self` by value called on a `dyn` value (`unsized_fn_params`): the vtable slot is a shim that
// moves the value out of the object (rustc's `VTableShim`), with the caller's location passed through when the trait
// declaration is `#[track_caller]` (tests/ui `unsized-locals/track-caller-vtable-shim`).
#![feature(unsized_fn_params)]
#![allow(internal_features)]

use std::panic::Location;

trait Consume {
    #[track_caller]
    fn consume(self, tag: &str) -> u32;
    fn describe(&self) -> String;
}

struct Loud(u32);

impl Drop for Loud {
    fn drop(&mut self) {
        println!("drop Loud({})", self.0);
    }
}

impl Consume for u8 {
    fn consume(self, tag: &str) -> u32 {
        println!("{tag}: u8 {self} at line {}", Location::caller().line());
        self as u32 * 2
    }
    fn describe(&self) -> String {
        format!("u8 {}", self)
    }
}

impl Consume for Loud {
    fn consume(self, tag: &str) -> u32 {
        println!("{tag}: Loud({}) at line {}", self.0, Location::caller().line());
        self.0 + 100
    }
    fn describe(&self) -> String {
        format!("Loud({})", self.0)
    }
}

impl Consume for (String, [u64; 3]) {
    fn consume(self, tag: &str) -> u32 {
        println!("{tag}: {} {:?} at line {}", self.0, self.1, Location::caller().line());
        self.1.iter().sum::<u64>() as u32
    }
    fn describe(&self) -> String {
        format!("pair {}", self.0)
    }
}

fn main() {
    let items: Vec<Box<dyn Consume>> =
        vec![Box::new(7_u8), Box::new(Loud(5)), Box::new((String::from("big"), [1, 2, 3]))];
    for item in items {
        println!("{}", item.describe());
        let n = item.consume("by value");
        println!("result {n}");
    }
    let one: Box<dyn Consume> = Box::new(Loud(9));
    println!("before");
    println!("{}", one.consume("single"));
    println!("after");
}
