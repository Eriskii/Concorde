// A tuple expression checked against an expected type coerces each element to the expected element type (TYPES.md
// rule 323): call and method arguments and struct literal fields too (rustc's `check_argument_types` and
// `check_expr_struct_fields` give the tuple its expectation), so a boxed closure in a tuple argument is unsized to
// `Box<dyn Fn>` instead of making `Box::new` take the object type.
pub trait Service {
    type Request;
    fn call(&self, req: Self::Request) -> i32;
}

pub struct ClientMap;

impl Service for ClientMap {
    type Request = (Box<dyn Fn(i32) -> i32>,);
    fn call(&self, req: Self::Request) -> i32 {
        (req.0)(4)
    }
}

struct Holder {
    pair: (Box<dyn Fn() -> &'static str>, &'static [u8]),
}

fn take(p: (&[u32], Box<dyn std::fmt::Debug>)) {
    println!("{:?} {:?}", p.0, p.1);
}

fn main() {
    println!("{}", ClientMap.call((Box::new(|x| x * 3),)));
    let h = Holder { pair: (Box::new(|| "boxed"), &[1, 2, 3]) };
    println!("{} {:?}", (h.pair.0)(), h.pair.1);
    take((&[7, 8], Box::new("debug")));
}
