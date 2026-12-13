// A labeled block in an expected position (a borrow's operand, an argument; TYPES.md rules 780, 781): its `break`
// values and its tail wait for the block's type as a plain block's tail does, so they unsize to it. `h(&{ 'l: { if c {
// break 'l gbox(S("ab")); } Box::new(D(1)) } })` against `&Box<dyn Tr>`: the first value decided the block a
// `Box<S>`, and `Box::new`'s `T` became the object type (a `Box::<dyn Tr>::new` that trapped). Found by the fuzzer
// (`tools/fuzz`, seed 5016).
trait Tr {
    fn f(&self) -> String;
}

struct D(u32);
struct S(&'static str);

impl Tr for D {
    fn f(&self) -> String {
        format!("D{}", self.0)
    }
}

impl Tr for S {
    fn f(&self) -> String {
        format!("S{}", self.0)
    }
}

fn gbox<T>(x: T) -> Box<T> {
    Box::new(x)
}

fn h(p: &Box<dyn Tr>) -> String {
    p.f()
}

fn k(p: Box<dyn Tr>) -> String {
    p.f()
}

fn main() {
    for c in [true, false] {
        println!("{}", h(&{ 'l: {
            if c {
                break 'l gbox(S("ab"));
            }
            Box::new(D(1))
        } }));
        println!("{}", k('m: {
            if !c {
                break 'm Box::new(D(2));
            }
            gbox(S("cd"))
        }));
    }
}
