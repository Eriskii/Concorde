// Ergonomic clones (tests/ui ergonomic-clones/closure/*): `x.use` copies a `Copy` value, calls `Clone::clone(&x)` on a
// `UseCloned` one and moves anything else; a plain closure that only `.use`s an upvar borrows it (one clone per call,
// rustc #157141), a `move` closure moves it in, and a `use ||` closure clones a `UseCloned` capture into itself once
// and moves the others.
#![feature(ergonomic_clones)]
#![allow(incomplete_features)]

use std::clone::UseCloned;
use std::sync::atomic::{AtomicUsize, Ordering};

static CLONES: AtomicUsize = AtomicUsize::new(0);

struct Thing(u32);

impl Clone for Thing {
    fn clone(&self) -> Self {
        CLONES.fetch_add(1, Ordering::Relaxed);
        Thing(self.0 + 1)
    }
}

impl UseCloned for Thing {}

impl Drop for Thing {
    fn drop(&mut self) {
        println!("drop Thing({})", self.0);
    }
}

struct Plain(u32);

impl Drop for Plain {
    fn drop(&mut self) {
        println!("drop Plain({})", self.0);
    }
}

fn clones() -> usize {
    CLONES.load(Ordering::Relaxed)
}

fn main() {
    let x = Thing(1);
    let y = x.use;
    println!("x {} y {} clones {}", x.0, y.0, clones());
    let n = 5u32;
    let m = n.use;
    let p = Plain(7);
    let q = p.use;
    println!("n {} m {} q {}", n, m, q.0);

    let c = || {
        let z = x.use;
        z.0
    };
    println!("plain closure {} {} clones {}", c(), c(), clones());

    let w = Thing(20);
    let d = use || w.0 + x.0;
    println!("use closure {} clones {}", d(), clones());
    drop(d);
    println!("w still here {}", w.0);

    // A whole `UseCloned` value captured by a `use ||` closure is cloned in once.
    let g = use || {
        let r = &w;
        r.0
    };
    println!("use closure whole {} {} clones {}", g(), g(), clones());
    drop(g);

    let pl = Plain(30);
    let e = use || pl.0 + 1;
    println!("use closure moving {} clones {}", e(), clones());
    drop(e);

    let v = Thing(40);
    let f = move || {
        let u = v.use;
        u.0
    };
    println!("move closure {} {} clones {}", f(), f(), clones());
    drop(f);
    println!("end");
}
