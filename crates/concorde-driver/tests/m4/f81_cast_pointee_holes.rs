// A pointer cast whose target pointee is unknown only in part (`$var as *const Receiver<_> as *const u8` in
// crossbeam's `select!`): the `_` takes the source pointee's argument, as the coercion rustc tries first unifies them,
// and the cast waits while its operand's type is unknown (docs/TYPES.md rule 667). It was left undecided, and a
// zerocopy-like global where-clause beside an impl (rule 666) selects the impl.
#![allow(dead_code)]
use std::fmt::Debug;

#[derive(Debug)]
struct R<T>(T);

trait H: Debug {}
impl<T: Debug> H for R<T> {}

trait Known {
    type Meta: Debug + Default;
}
impl Known for u16 {
    type Meta = ();
}

struct Header(u16);

impl Header
where
    u16: Known,
{
    fn meta() -> <u16 as Known>::Meta {
        Default::default()
    }
}

fn main() {
    let r = R("a");
    let v = &r;
    let p = v as *const R<_>;
    let q = v as *const R<_> as *const u8;
    println!("{}", p as *const u8 == q);
    let mut sel: [(&dyn H, usize, *const u8); 1] = [(v, 9, std::ptr::null())];
    sel[0] = (v, 0, v as *const R<_> as *const u8);
    println!("{:?} {} {}", sel[0].0, sel[0].1, sel[0].2 == q);
    println!("{:?}", Header::meta());
}
