//@ editions: 2021
// An assignment to a by-value capture of a `FnOnce` closure's body drops the old value only if the capture still holds
// one: `v.0.0 = v.0.0;` moves it out first, so nothing is dropped there, and the value written back is the capture's
// again, dropped at the body's end. The assignment dropped the moved-out value at once. Found by the fuzzer
// (`tools/fuzz`, seed 7092).
#[derive(Debug)]
struct D(u32);

impl Drop for D {
    fn drop(&mut self) {
        println!("drop D({})", self.0);
    }
}

fn gapply<T, R, F: FnOnce(T) -> R>(x: T, f: F) -> R {
    f(x)
}

fn main() {
    let mut v = ((D(1), D(2)), 5);
    gapply(3, |k: u32| {
        println!("in {}", k);
        v.0.0 = v.0.0;
        println!("after");
    });
    println!("end");
    let mut w = (D(3), D(4));
    let c = || {
        w.1 = w.1;
        println!("c");
    };
    c();
    println!("end2 {:?}", w.0);
    let mut x = D(5);
    let c2 = move || {
        x = x;
        println!("c2");
    };
    c2();
    let mut y = (D(6), 7u8);
    gapply((), |()| {
        if y.1 == 7 {
            y.0 = D(8);
        }
        println!("y");
    });
    println!("end3");
}
