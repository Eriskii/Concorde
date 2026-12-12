// `main` returning `Result`: an `Err` prints `Error: ..` and exits 1; a panic inside still unwinds through it.
use std::fmt;

struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

#[derive(Debug)]
struct E(u32);
impl fmt::Display for E {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "E{}", self.0)
    }
}

fn step(i: u32) -> Result<u32, E> {
    if i == 3 { Err(E(i)) } else { Ok(i) }
}

fn main() -> Result<(), E> {
    let _g = D("main guard");
    let r = std::panic::catch_unwind(|| {
        let _p = D("in catch");
        let v: Vec<u32> = Vec::new();
        v[0]
    });
    println!("caught {}", r.is_err());
    for i in 0..5 {
        let x = step(i)?;
        println!("step {}", x);
    }
    Ok(())
}
