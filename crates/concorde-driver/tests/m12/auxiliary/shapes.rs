//@ edition: 2021
//@ proc-macro: describe.rs
// A library crate that uses a proc macro of its own (the program does not name it).
extern crate describe;

pub trait Describe {
    fn describe(&self) -> String;
}

#[derive(describe::Describe)]
pub struct Circle {
    pub r: f64,
}

impl Circle {
    pub fn area(&self) -> f64 {
        3.0 * self.r * self.r
    }
}
