//@ editions: 2021
// `mem::forget`, `ManuallyDrop`, `mem::replace` / `take` / `swap`, `Option::take`, `drop`.
use std::mem::{self, ManuallyDrop};
#[derive(Default)]
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

fn main() {
    println!("forget");
    let a = D("forgotten");
    mem::forget(a);
    mem::forget(D("forgotten temp"));
    println!("manually drop");
    let mut m = ManuallyDrop::new(D("manual"));
    println!("inner {}", m.0);
    unsafe { ManuallyDrop::drop(&mut m) };
    let n = ManuallyDrop::new(D("never dropped"));
    println!("n {}", n.0);
    let o = ManuallyDrop::new(D("into inner"));
    let o = ManuallyDrop::into_inner(o);
    println!("o {}", o.0);
    println!("replace");
    let mut r = D("old");
    let old = mem::replace(&mut r, D("new"));
    println!("got {}", old.0);
    drop(old);
    println!("take");
    let mut t = D("taken");
    let taken = mem::take(&mut t);
    println!("taken {} left {:?}", taken.0, t.0);
    println!("swap");
    let mut x = D("x");
    let mut y = D("y");
    mem::swap(&mut x, &mut y);
    println!("x {} y {}", x.0, y.0);
    println!("option take");
    let mut opt = Some(D("in option"));
    let got = opt.take();
    println!("is none {}", opt.is_none());
    drop(got);
    println!("option replace");
    let mut p = Some(D("p old"));
    let prev = p.replace(D("p new"));
    println!("prev {}", prev.as_ref().map(|d| d.0).unwrap_or("-"));
    println!("explicit drop order");
    let e1 = D("e1");
    let e2 = D("e2");
    drop(e1);
    println!("between");
    drop(e2);
    println!("end");
}
