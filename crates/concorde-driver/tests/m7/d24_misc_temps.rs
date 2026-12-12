//@ editions: 2015 2021 2024
// Temporaries in `return` values, indexing, consts with drop glue, closure bodies, `println!` arguments, labeled
// blocks with nested matches, and closures' capture order.
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
impl D {
    fn len(&self) -> usize {
        self.0.len()
    }
    fn idx(&self) -> usize {
        1
    }
}
const C: D = D("const");

fn ret_temps() -> usize {
    let _l = D("ret local");
    return D("ret temp").len();
}

fn index_temps() {
    println!("index_temps");
    let v = [10, 20, 30];
    let x = v[D("index temp").idx()];
    println!("x {}", x);
}

fn consts() {
    println!("consts");
    let _a = C;
    C;
    let _ = C;
    println!("len {}", C.len());
    println!("end");
}

fn closure_bodies() {
    println!("closure_bodies");
    let f = || D("closure temp").len();
    println!("f {}", f());
    let g = || {
        let _l = D("closure local");
        D("closure tail temp").len()
    };
    println!("g {}", g());
}

fn print_args() {
    println!("print_args");
    println!("arg {} {}", D("print a").len(), D("print b").0);
    println!("after");
}

fn labeled_match(k: u32) -> usize {
    println!("labeled_match {}", k);
    'b: {
        let _l = D("labeled local");
        match D("labeled scrutinee").len() {
            n if k == 0 => break 'b n,
            _ => {}
        }
        let _m = D("after match");
        0
    }
}

fn capture_order() {
    println!("capture_order");
    let a = D("cap a");
    let b = D("cap b");
    let c = D("cap c");
    let f = move || {
        let _ = (&c, &a, &b);
        println!("closure");
    };
    f();
    drop(f);
    println!("end");
}

fn main() {
    println!("ret {}", ret_temps());
    index_temps();
    consts();
    closure_bodies();
    print_args();
    println!("labeled {}", labeled_match(0));
    println!("labeled {}", labeled_match(1));
    capture_order();
}
