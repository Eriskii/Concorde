//@ edition: 2021
// Panics and locations in a library: `file!`/`line!` and the location of a panic name the library's file as it was
// given to its compiler; drops of library types; `#[track_caller]` reporting the caller's location in the program.
pub fn here() -> (&'static str, u32) {
    (file!(), line!())
}

pub fn boom(x: u32) -> u32 {
    if x > 2 {
        panic!("boom at {}", x);
    }
    x
}

#[track_caller]
pub fn check(ok: bool) {
    if !ok {
        panic!("check failed");
    }
}

pub struct Noisy(pub &'static str);

impl Drop for Noisy {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

pub fn add(a: u8, b: u8) -> u8 {
    a + b
}
