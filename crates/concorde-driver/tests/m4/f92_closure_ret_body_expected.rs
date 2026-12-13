// A closure with a return type checks its body against it, as a fn body: the arms of a `match` tail each coerce to
// `Box<dyn Tr>` (`|| -> Box<dyn Tr> { match k { 0 => Box::new(A), 1 => Box::new(B), _ => gbox(C) } }`). The body's
// coercion to the return type waited for the `match`'s type, the arms for the body's: they met by unification in the
// second phase (a false type error). Found by the fuzzer (seed 5006).
use std::fmt::Debug;

trait Tr: Debug {
    fn name(&self) -> String;
}

#[derive(Debug)]
struct S0(u64);
#[derive(Debug)]
struct S1(S0);

impl Tr for S0 {
    fn name(&self) -> String {
        format!("S0 {}", self.0)
    }
}

impl Tr for S1 {
    fn name(&self) -> String {
        format!("S1 {}", (self.0).0)
    }
}

impl Tr for String {
    fn name(&self) -> String {
        self.clone()
    }
}

impl Drop for S0 {
    fn drop(&mut self) {
        println!("drop S0 {}", self.0);
    }
}

fn gbox<T>(x: T) -> Box<T> {
    Box::new(x)
}

fn main() {
    for k in 0..3u32 {
        let f = || -> Box<dyn Tr> {
            match k % 3 {
                0 => Box::new(S0(3)),
                1 => (Box::new(String::from("q"))),
                _ => gbox(S1(S0(9))),
            }
        };
        println!("{}", f().name());
        let g = move || -> Box<dyn Tr> { if k == 1 { Box::new(S0(k as u64)) } else { gbox(String::from("e")) } };
        println!("{}", g().name());
    }
    let r = std::panic::catch_unwind(|| -> Box<dyn Tr> {
        let v = vec![1u32];
        match v[0] {
            1 => Box::new(S0(11)),
            _ => Box::new(String::new()),
        }
    });
    println!("{}", r.map(|b| b.name()).unwrap_or_default());
}
