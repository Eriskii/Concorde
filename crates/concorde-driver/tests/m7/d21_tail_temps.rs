//@ editions: 2015 2021 2024
// Tail expression temporaries: a function's tail, a block's tail in a statement, nested blocks, a tail `match`.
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
    fn opt(&self) -> Option<usize> {
        Some(self.0.len())
    }
}

fn fn_tail() -> usize {
    let _l = D("fn local");
    D("fn tail temp").len()
}

fn fn_tail_match() -> usize {
    let _l = D("match fn local");
    match D("tail scrutinee").opt() {
        Some(n) => n,
        None => 0,
    }
}

fn fn_tail_if_let() -> usize {
    let _l = D("if-let fn local");
    if let Some(n) = D("tail if-let scrutinee").opt() { n } else { 0 }
}

fn nested_blocks() -> usize {
    let _a = D("outer local");
    {
        let _b = D("inner local");
        {
            let _c = D("innermost local");
            D("deep tail temp").len()
        }
    }
}

fn main() {
    println!("fn_tail {}", fn_tail());
    println!("fn_tail_match {}", fn_tail_match());
    println!("fn_tail_if_let {}", fn_tail_if_let());
    println!("nested {}", nested_blocks());
    println!("statement block");
    let x = {
        let _s = D("stmt block local");
        D("stmt block tail").len()
    } + D("after block").len();
    println!("x {}", x);
    println!("unit block statement");
    {
        let _u = D("unit block local");
        D("unit block tail").len();
    }
    println!("end");
}
