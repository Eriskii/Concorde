// When a type's `Drop::drop` panics, its drop glue still drops its fields while unwinding: an enum's active variant's
// fields as a struct's (they stayed alive, so a channel's sender was never dropped and a `recv` waited forever).
use std::sync::mpsc::{Sender, channel};

struct Loud(u8);

impl Drop for Loud {
    fn drop(&mut self) {
        println!("drop field {}", self.0);
    }
}

enum Foo {
    A { x: Loud, y: Loud },
    B(Loud),
    C(Sender<u8>, Loud),
}

impl Drop for Foo {
    fn drop(&mut self) {
        match self {
            Foo::A { .. } => panic!("A's drop"),
            Foo::B(l) => println!("B's drop {}", l.0),
            Foo::C(s, _) => {
                s.send(1).unwrap();
                panic!("C's drop");
            }
        }
    }
}

fn main() {
    let r = std::panic::catch_unwind(|| {
        let _v = Foo::A { x: Loud(1), y: Loud(2) };
    });
    println!("caught {}", r.is_err());
    drop(Foo::B(Loud(3)));
    let (tx, rx) = channel();
    let t = std::thread::spawn(move || {
        let _v = Foo::C(tx, Loud(4));
    });
    let (a, b) = (rx.recv().ok(), rx.recv().ok());
    let joined = t.join().is_err();
    println!("{a:?} {b:?} joined {joined}");
}
