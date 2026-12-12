//@ editions: 2021 2024
// `break` with values, labeled blocks, `continue` and `break` out of `while let` and nested scopes.
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
impl D {
    fn opt(&self, some: bool) -> Option<usize> {
        if some { Some(self.0.len()) } else { None }
    }
}

fn break_value() {
    println!("break_value");
    let mut i = 0;
    let v = loop {
        let _l = D("loop local");
        i += 1;
        if i == 2 {
            break D("break value");
        }
    };
    println!("got {}", v.0);
}

fn break_value_temps() {
    println!("break_value_temps");
    let n = loop {
        let _l = D("loop local");
        break D("temp in break").0.len();
    };
    println!("n {}", n);
}

fn labeled_block(early: bool) {
    println!("labeled_block {}", early);
    let r = 'b: {
        let _a = D("block a");
        if early {
            let _inner = D("inner");
            break 'b D("early value");
        }
        let _b = D("block b");
        D("tail value")
    };
    println!("r {}", r.0);
}

fn while_let_continue_break() {
    println!("while_let_continue_break");
    let mut i = 0;
    while let Some(n) = D("scrutinee temp").opt(i < 5) {
        i += 1;
        let _l = D("body local");
        if i == 2 {
            println!("continue at {}", i);
            continue;
        }
        if i == 4 {
            println!("break at {}", i);
            break;
        }
        println!("body {} {}", i, n);
    }
    println!("after while let");
}

fn while_cond_break() {
    println!("while_cond_break");
    let mut i = 0;
    while D("cond temp").opt(i < 3).is_some() {
        i += 1;
        if i == 2 {
            break;
        }
        println!("body {}", i);
    }
    println!("after while");
}

fn nested_labels() {
    println!("nested_labels");
    let _o = D("outer local");
    'outer: for i in 0..3 {
        let _a = D("outer body");
        for j in 0..3 {
            let _b = D("inner body");
            if j == 1 {
                continue 'outer;
            }
            if i == 2 {
                break 'outer;
            }
            println!("i {} j {}", i, j);
        }
    }
    println!("after loops");
}

fn match_break() {
    println!("match_break");
    let mut i = 0;
    loop {
        i += 1;
        match D("match scrutinee").opt(i > 1) {
            Some(_) => break,
            None => continue,
        }
    }
    println!("after loop {}", i);
}

fn loop_in_let() {
    println!("loop_in_let");
    let mut k = 0;
    let x = loop {
        k += 1;
        let t = D("loop temp holder");
        if k < 3 {
            continue;
        }
        break t;
    };
    println!("x {}", x.0);
}

fn main() {
    break_value();
    break_value_temps();
    labeled_block(true);
    labeled_block(false);
    while_let_continue_break();
    while_cond_break();
    nested_labels();
    match_break();
    loop_in_let();
}
