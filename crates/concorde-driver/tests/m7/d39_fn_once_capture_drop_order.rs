//@ editions: 2021 2024
// A `FnOnce` closure drops the by-value captures it did not move out at its end in capture order, as rustc drops the
// environment's fields in order, after the closure's own parameters and locals. They were dropped last capture first,
// like locals. Found by the fuzzer (`tools/fuzz`, seeds 1106, 5016, 6061).
#[derive(Debug)]
struct D(u32);

impl Drop for D {
    fn drop(&mut self) {
        println!("drop D({})", self.0);
    }
}

#[derive(Debug)]
struct S(&'static str);

impl Drop for S {
    fn drop(&mut self) {
        println!("drop S {}", self.0);
    }
}

fn once<R>(f: impl FnOnce(D) -> R) -> R {
    f(D(100))
}

fn main() {
    let a = D(1);
    let b = D(2);
    let c = move || {
        if false {
            drop(a);
        }
        let _ = &b;
        7
    };
    println!("{}", c());
    let v = vec![D(3)];
    let mut s = S("s");
    let r: Result<u32, String> = Err("e".into());
    let c2 = move || {
        match &r {
            Ok(5) => drop(v),
            _ => {}
        }
        if r.is_ok() {
        } else {
            s = s;
        }
        let local = D(4);
        local.0
    };
    println!("{}", c2());
    let x = D(5);
    let y = S("y");
    let z = D(6);
    println!("{}", once(move |p| {
        let w = D(7);
        if p.0 == 0 {
            drop(y);
        }
        x.0 + z.0 + w.0
    }));
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe({
        let (m, n) = (D(8), D(9));
        move || -> u32 {
            if m.0 == 0 {
                drop(n);
            }
            m.0
        }
    }));
    println!("{:?}", res);
}
