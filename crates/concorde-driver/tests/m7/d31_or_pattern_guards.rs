// A match guard runs once for each alternative of an or-pattern that matches (each is a candidate of its own), and
// its temporaries and `if let` bindings are dropped each time it fails.
use std::cell::RefCell;

struct Log<'a>(&'a RefCell<Vec<u32>>, u32);

impl Drop for Log<'_> {
    fn drop(&mut self) {
        self.0.borrow_mut().push(self.1);
        println!("drop {}", self.1);
    }
}

fn log(o: &RefCell<Vec<u32>>, n: u32) -> Log<'_> {
    Log(o, n)
}

fn main() {
    let o = RefCell::new(vec![]);
    let mut x = 1;
    match log(&o, 8) {
        _ | _ | _ if let _ = log(&o, x)
            && {
                x += 1;
                false
            } =>
        {
            unreachable!()
        }
        _ if let _ = log(&o, 5)
            && {
                o.borrow_mut().push(4);
                false
            } =>
        {
            unreachable!()
        }
        _ if let _ = log(&o, 7)
            && true =>
        {
            log(&o, 6);
        }
        _ => unreachable!(),
    }
    println!("{:?}", o.borrow());
    let v = Some(3);
    let mut tries = 0;
    let r = match v {
        Some(1) | Some(3) | Some(_) if {
            tries += 1;
            tries == 3
        } =>
        {
            "third"
        }
        _ => "none",
    };
    println!("{r} {tries}");
    let pair = (2, 9);
    match pair {
        (n, 9) | (9, n) if n % 2 == 1 => println!("odd {n}"),
        (n, _) | (_, n) if n > 5 => println!("big {n}"),
        _ => println!("other"),
    }
}
