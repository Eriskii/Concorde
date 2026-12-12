//@ editions: 2021 2024
// Exits across nested loops of different kinds: labeled `continue` out of a `while let`, `break` out of a `for`
// inside a `while let`, `?` and `return` in their bodies, a labeled block inside a loop.
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
impl D {
    fn opt(&self, some: bool) -> Option<u32> {
        if some { Some(1) } else { None }
    }
}

fn labeled_continue() {
    println!("labeled_continue");
    let mut i = 0;
    'outer: while let Some(_) = D("outer scrutinee").opt(i < 2) {
        i += 1;
        let _o = D("outer body");
        let mut j = 0;
        while let Some(_) = D("inner scrutinee").opt(j < 2) {
            j += 1;
            let _b = D("inner body");
            if j == 1 {
                continue 'outer;
            }
        }
    }
    println!("end");
}

fn for_in_while_let() {
    println!("for_in_while_let");
    let mut i = 0;
    while let Some(_) = D("w scrutinee").opt(i < 1) {
        i += 1;
        for d in vec![D("f0"), D("f1")] {
            if d.0 == "f0" {
                break;
            }
        }
        println!("after for");
    }
    println!("end");
}

fn try_in_while_let(fail: bool) -> Option<u32> {
    println!("try_in_while_let {}", fail);
    let mut i = 0;
    while let Some(n) = D("t scrutinee").opt(i < 2) {
        i += 1;
        let _l = D("t body");
        let r: Option<u32> = if fail { None } else { Some(n) };
        r?;
    }
    Some(i)
}

fn block_in_loop() {
    println!("block_in_loop");
    for i in 0..2 {
        let v = 'blk: {
            let _a = D("blk local");
            if i == 0 {
                break 'blk D("early").0.len();
            }
            D("late").0.len()
        };
        println!("v {}", v);
    }
    println!("end");
}

fn main() {
    labeled_continue();
    for_in_while_let();
    println!("{:?}", try_in_while_let(false));
    println!("{:?}", try_in_while_let(true));
    block_in_loop();
}
