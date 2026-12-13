// The value of an assignment is checked against the place's type (rustc's `check_expr_assign`), so a tuple's elements
// coerce to the place's element types: crossbeam-channel's `select!` writes `sel[i] = (r, i, ptr)` with `r:
// &Receiver<T>` into a `(&dyn SelectHandle, usize, *const u8)` array. The tuple stayed `(&Receiver<T>, usize, *const
// u8)`: 24 bytes stored over a 32-byte element, the handle's vtable was the index, and the select crashed. The body of
// a closure with a return type and a `break` value have expectations too.
trait Handle {
    fn name(&self) -> String;
}

struct Recv(u64);

impl Handle for Recv {
    fn name(&self) -> String {
        format!("recv {}", self.0)
    }
}

struct Pair {
    h: (&'static dyn Handle, u32),
    boxed: (Box<dyn Handle>, &'static str),
}

static NEVER: Recv = Recv(0);
static FIRST: Recv = Recv(1);

fn main() {
    let a = Recv(10);
    let b = Recv(20);
    let never: &dyn Handle = &NEVER;
    let mut sel = [(never, 0, std::ptr::null()); 3];
    sel[1] = (&a, 1, &a as *const Recv as *const u8);
    sel[2] = (&b, 2, &b as *const Recv as *const u8);
    for &(h, i, p) in sel.iter() {
        println!("{} {} {}", h.name(), i, p.is_null());
    }
    let mut t = (never, 7usize);
    t = (&b, 8);
    println!("{} {}", t.0.name(), t.1);
    let mut p = Pair { h: (never, 0), boxed: (Box::new(Recv(5)), "five") };
    p.h = (&FIRST, 1);
    p.boxed = (Box::new(Recv(6)), "six");
    println!("{} {} {} {}", p.h.0.name(), p.h.1, p.boxed.0.name(), p.boxed.1);
    let f = || -> (&'static dyn Handle, u8) { (&FIRST, 1) };
    let r = f();
    println!("{} {}", r.0.name(), r.1);
    let mut n = 0;
    let v: (&dyn Handle, u8) = loop {
        n += 1;
        if n == 3 {
            break (&b, n);
        }
    };
    println!("{} {}", v.0.name(), v.1);
    let w: (&dyn Handle, u8) = 'blk: {
        if n > 2 {
            break 'blk (&a, 4);
        }
        (&b, 5)
    };
    println!("{} {}", w.0.name(), w.1);
    let (x, y);
    (x, y) = (&a, 3);
    let z: &dyn Handle = x;
    println!("{} {}", z.name(), y);
}
