//@ edition: 2021
//@ aux-build: state.rs
// Library state used from the program and from a thread: an atomic static, a thread local, generic impls of the
// library's traits instantiated with this crate's types, an associated type and const.
extern crate state;

use state::{Container, Named, Wrapper};

#[derive(Debug)]
struct Mine(u8);

struct Plain;

impl Named for Plain {
    const KIND: &'static str = "plain";
    fn name(&self) -> String {
        "Plain".into()
    }
}

fn main() {
    state::bump();
    state::bump();
    let h = std::thread::spawn(|| {
        state::bump();
        state::enter()
    });
    println!("thread depth {}", h.join().unwrap());
    println!("calls {}", state::CALLS.load(std::sync::atomic::Ordering::SeqCst));
    println!("depth {} {}", state::enter(), state::enter());
    println!("{}", state::describe(&Wrapper(Mine(3))));
    println!("{}", state::describe(&Plain));
    println!("{:?}", vec![Mine(1), Mine(2)].first());
    println!("{}", <Wrapper<u8> as Named>::KIND);
}
