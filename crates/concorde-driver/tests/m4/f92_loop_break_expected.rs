// A `loop` in an expected position passes the position's type on to its `break` values, as an `if` to its arms (rustc's
// `check_expr_break` checks a value against the loop's expected type): in
// `let v: Box<Box<dyn Tr>> = match k { .., _ => loop { break Box::new(gbox(D(26))); } }` the `break` value's `Box::new`
// has the expected input `Box<dyn Tr>`, so `gbox(D(26))` unsizes. The value decided the loop's type `Box<Box<D>>`
// first, and its coercion to `Box<Box<dyn Tr>>` was taken for an unsizing lowering rejects. Found by the fuzzer (seeds
// 7107, 7152, 7170).
use std::fmt::Debug;

trait Tr: Debug {
    fn n(&self) -> u32;
}

#[derive(Debug)]
struct D(u32);

impl Tr for D {
    fn n(&self) -> u32 {
        self.0
    }
}

impl Tr for u32 {
    fn n(&self) -> u32 {
        *self
    }
}

impl Drop for D {
    fn drop(&mut self) {
        println!("drop D({})", self.0);
    }
}

fn gbox<T>(x: T) -> Box<T> {
    Box::new(x)
}

fn take(b: Box<Box<dyn Tr>>) -> u32 {
    b.n()
}

fn main() {
    for k in 0..3u32 {
        let v: Box<Box<dyn Tr>> = match k {
            0 => Box::new(gbox(D(1))),
            1 => gbox(Box::new(778u32) as Box<dyn Tr>),
            _ => loop {
                break Box::new(gbox(D(26)));
            },
        };
        println!("{:?} {}", v, v.n());
    }
    let mut i = 0;
    let w = take(loop {
        i += 1;
        if i > 2 {
            break gbox(gbox(D(i)));
        }
    });
    println!("{}", w);
    let x: Box<dyn Tr> = 'b: {
        if i == 3 {
            break 'b gbox(D(40));
        }
        Box::new(41u32)
    };
    println!("{:?}", x);
}
