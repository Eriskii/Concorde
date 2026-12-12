// Temporaries of `if let`, `while let` and `match` scrutinees, edition 2021 (e04: 2024, where `if let` rescopes
// them: dropped before `else`, and at the end of the then-block).
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
impl D {
    fn get(&self, some: bool) -> Option<usize> {
        if some { Some(self.0.len()) } else { None }
    }
}

fn main() {
    if let Some(n) = D("if-let temp, then").get(true) {
        println!("then {}", n);
    } else {
        println!("else");
    }
    println!("after if-let 1");
    if let Some(n) = D("if-let temp, else").get(false) {
        println!("then {}", n);
    } else {
        println!("else");
    }
    println!("after if-let 2");
    let x = if let Some(n) = D("if-let in let").get(true) { n } else { 0 };
    println!("after if-let 3 {}", x);
    let mut i = 0;
    while let Some(_) = D("while-let temp").get(i < 2) {
        println!("while body {}", i);
        i += 1;
    }
    println!("after while-let");
    match D("match temp").get(true) {
        Some(n) => println!("arm {}", n),
        None => println!("none"),
    }
    println!("after match");
    let y = match D("match in let").get(false) {
        Some(n) => n,
        None => {
            println!("none arm");
            7
        }
    };
    println!("after match 2 {}", y);
    if D("plain if temp").get(true).is_some() {
        println!("plain then");
    }
    println!("end");
}
