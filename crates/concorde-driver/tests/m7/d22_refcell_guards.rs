//@ editions: 2021 2024
// `RefCell` guards as temporaries: where each is dropped decides whether a later borrow succeeds.
use std::cell::RefCell;

fn free(c: &RefCell<Vec<u32>>) -> bool {
    c.try_borrow_mut().is_ok()
}

fn main() {
    let c = RefCell::new(vec![1, 2, 3]);
    println!("if cond {}", if c.borrow().len() > 1 { free(&c) } else { false });
    if c.borrow().len() > 1 && free(&c) {
        println!("and rhs free");
    }
    let n = match c.borrow().len() {
        3 => free(&c),
        _ => true,
    };
    println!("match scrutinee {}", n);
    let mut i = 0;
    while c.borrow().len() > i {
        i += 1;
        if i == 1 {
            println!("while body free {}", free(&c));
        }
    }
    if let Some(x) = c.borrow().first().copied() {
        println!("if-let then free {} {}", free(&c), x);
    } else {
        println!("unreachable");
    }
    if let Some(_) = c.borrow().get(10) {
        println!("unreachable");
    } else {
        println!("if-let else free {}", free(&c));
    }
    let m = c.borrow().len() + if free(&c) { 1 } else { 0 };
    println!("binary {}", m);
    let s = format!("{}", c.borrow().len());
    println!("after format {} {}", s, free(&c));
    let v: Vec<bool> = (0..2).map(|_| free(&c)).collect();
    println!("closure {:?}", v);
    let g = c.borrow();
    println!("held {} {}", g.len(), free(&c));
    drop(g);
    println!("released {}", free(&c));
    {
        let _r = &c.borrow()[0];
        println!("extended guard {}", free(&c));
    }
    println!("after block {}", free(&c));
    let k = loop {
        if c.borrow().len() == 3 {
            break free(&c);
        }
    };
    println!("loop break {}", k);
    let t = (c.borrow().len(), free(&c));
    println!("tuple {:?}", t);
    println!("tail {}", tail(&c));
}

fn tail(c: &RefCell<Vec<u32>>) -> bool {
    let _l = c.borrow().len();
    match c.borrow().first() {
        Some(_) => free(c),
        None => true,
    }
}
