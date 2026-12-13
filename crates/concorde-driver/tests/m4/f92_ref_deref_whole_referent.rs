// A reference coerces to another by unifying the whole referent at each autoderef step, as rustc's
// `coerce_borrowed_pointer` does: `&mut v` with `v: Box<Box<D>>` as `&mut Box<D>` derefs once. The heads matched (both
// `Box`), the referents were unified and `Box<D>` met `D` (a false type error). Found by the fuzzer (seeds 3, 5003).
use std::rc::Rc;

#[derive(Debug, Clone)]
struct D(u32);

impl Drop for D {
    fn drop(&mut self) {
        println!("drop D({})", self.0);
    }
}

fn show(b: &Box<D>) -> u32 {
    b.0
}

fn bump(b: &mut Box<D>) {
    b.0 += 10;
}

fn main() {
    let mut v: Box<Box<D>> = Box::new(Box::new(D(1)));
    {
        let m: &mut Box<D> = &mut v;
        m.0 += 1;
        println!("{:?}", m);
    }
    bump(&mut v);
    println!("{}", show(&v));
    let r: Rc<Box<D>> = Rc::new(Box::new(D(5)));
    let s: &Box<D> = &r;
    println!("{} {}", show(&r), s.0);
    let bb: Box<Box<Box<D>>> = Box::new(Box::new(Box::new(D(7))));
    let t: &Box<D> = &bb;
    let u: &D = &bb;
    println!("{} {} {:?}", t.0, u.0, Clone::clone(&*(*v)));
}
