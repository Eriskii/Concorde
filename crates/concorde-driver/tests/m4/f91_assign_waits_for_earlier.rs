// An assignment's value waits through the first half of phase 1 when the place's type is not known yet (rustc checked
// the statements before it first): `let mut v = vec![if c { Box::new(D(51)) as Box<dyn Tr> } else { .. }]
// .pop().unwrap(); .. v = Box::new(String::new());` decides `v`'s type from the array's element (it waited for an
// expected type, which nothing gave), and the assigned box unsizes to it. Both decided at once before: `v` was a
// `Box<String>`, the first box was read as one (garbage, a panic in `fmt`). Found by the fuzzer (`tools/fuzz`, seed
// 1031).
trait Tr: std::fmt::Debug {}

#[derive(Debug)]
struct D(u32);

impl Tr for D {}
impl Tr for u32 {}
impl Tr for String {}

fn main() {
    let c = std::hint::black_box(true);
    let mut v = vec![(if c { (Box::new(D(51)) as Box<dyn Tr>) } else { (Box::new(165u32) as Box<dyn Tr>) })].pop().unwrap();
    let k = v;
    println!("{:?}", k);
    v = Box::new(String::from("after"));
    println!("{:?}", v);
    let mut w = [if c { &7u32 as &dyn Tr } else { &8u32 as &dyn Tr }][0];
    println!("{:?}", w);
    w = &D(9);
    println!("{:?}", w);
}
