// Field access skips fields not visible at the site and `.0` names only tuple-struct fields, so autoderef goes on
// (`boxed.0` on a `Box<Tuple>` is the tuple's field, not the box's private one); a closure that calls a slice
// method on a captured array (`arr.as_mut_ptr()`: deref pseudo-step, unsize, borrow) borrows the array.
mod m {
    pub struct P(pub u32, u32);
    impl P {
        pub fn new() -> P {
            P(1, 2)
        }
        pub fn second(&self) -> u32 {
            self.1
        }
    }
    pub struct W {
        pub a: u8,
        b: u8,
    }
    impl W {
        pub fn new() -> W {
            W { a: 3, b: 4 }
        }
        pub fn b(&self) -> u8 {
            self.b
        }
    }
}
struct T(u32, u32);

fn call<F: FnMut() -> usize>(mut f: F) -> usize {
    f()
}

fn main() {
    let b = Box::new(T(5, 6));
    println!("{} {}", b.0, b.1);
    let p = Box::new(m::P::new());
    println!("{} {}", p.0, p.second());
    let w = std::rc::Rc::new(m::W::new());
    println!("{} {}", w.a, w.b());
    let t = Box::new((7u8, 8u8));
    println!("{} {}", t.0, t.1);
    let mut s = String::new();
    std::io::Read::read_to_string(&mut &b"read"[..], &mut s).unwrap();
    println!("{}", s);

    let mut arr = [String::from("a"), String::from("b")];
    let n = call(|| {
        let p = arr.as_mut_ptr();
        unsafe { (*p).push('x') };
        arr.len()
    });
    println!("{} {:?}", n, arr);
    let mut nums = [1u32, 2];
    call(|| unsafe {
        *nums.as_mut_ptr().add(1) += 40;
        0
    });
    println!("{:?}", nums);
}
