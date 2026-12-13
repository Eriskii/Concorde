// The operand of a borrow has the borrow's expected referent as its expected type when that is sized (rustc's
// `check_expr_addr_of`), so a block's tail or an `if`'s / `match`'s arms coerce to it: `h(&mut { Box::new(D(1)) })`
// against `&mut Box<dyn Tr>` unsizes the box inside the block. The block's type was `Box::new`'s `Box<?T>`, and the
// borrow's coercion (no unsizing through `&mut`) made `?T` the object type: `Box::<dyn Tr>::new` could not be compiled
// and trapped when called. Found by the fuzzer (`tools/fuzz`, seeds 15, 18, 19).
trait Tr {
    fn f(&self) -> u32;
}

struct D(u32);

impl Tr for D {
    fn f(&self) -> u32 {
        self.0
    }
}

impl Drop for D {
    fn drop(&mut self) {
        println!("drop D({})", self.0);
    }
}

struct S(&'static str);

impl Tr for S {
    fn f(&self) -> u32 {
        self.0.len() as u32
    }
}

fn h(p: &mut Box<dyn Tr>) -> u32 {
    p.f()
}

fn g(p: &Box<dyn Tr>) -> u32 {
    p.f() + 100
}

fn sum(s: &[u8]) -> u32 {
    s.iter().map(|&x| x as u32).sum()
}

struct Holder<'a> {
    r: &'a Box<dyn Tr>,
}

fn main() {
    let c = std::hint::black_box(true);
    println!("{}", h(&mut { Box::new(D(1)) }));
    println!("{}", g(&{ Box::new(S("four")) }));
    println!("{}", h(&mut if c { Box::new(D(2)) } else { Box::new(D(3)) }));
    println!("{}", g(&if !c { Box::new(D(4)) } else { Box::new(S("xy")) }));
    println!("{}", h(&mut match 7 {
        0 => Box::new(D(5)),
        _ => Box::new(S("seven")),
    }));
    println!("{}", g(&{
        let k = 6;
        if c { Box::new(D(k)) } else { Box::new(D(k + 1)) }
    }));
    let r: &Box<dyn Tr> = &{ Box::new(D(8)) };
    println!("{}", r.f());
    let hd = Holder { r: &{ Box::new(D(9)) } };
    println!("{}", hd.r.f());
    // An unsized referent is no expectation: the operand keeps its type and the borrow unsizes.
    println!("{}", sum(&{ [1u8, 2, 3] }));
    println!("{}", sum(&if c { [4u8, 5] } else { [6, 7] }));
    let t: &dyn Tr = &{ D(10) };
    println!("{}", t.f());
}
