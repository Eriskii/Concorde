//@ editions: 2021 2024
// `return` from nested scopes and `?` in many positions: every live local and temporary is dropped, in order.
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
impl D {
    fn res(&self, ok: bool) -> Result<usize, String> {
        if ok { Ok(self.0.len()) } else { Err(format!("err from {}", self.0)) }
    }
    fn opt(&self, some: bool) -> Option<&'static str> {
        if some { Some(self.0) } else { None }
    }
}
fn take(a: D, n: usize) -> usize {
    println!("take {} {}", a.0, n);
    n
}

fn nested_return(n: u32) -> u32 {
    let _a = D("fn local");
    {
        let _b = D("block local");
        if n == 0 {
            let _c = D("if local");
            return 10;
        }
        let _d = D("after if");
        if n == 1 {
            return 11;
        }
    }
    let _e = D("tail local");
    12
}

fn try_let(ok: bool) -> Result<usize, String> {
    let _a = D("try_let local");
    let n = D("let temp").res(ok)?;
    println!("n {}", n);
    Ok(n)
}

fn try_arg(ok: bool) -> Result<usize, String> {
    let _a = D("try_arg local");
    let r = take(D("first arg"), D("second arg temp").res(ok)?);
    Ok(r)
}

fn try_chain(ok: bool) -> Option<usize> {
    let _a = D("try_chain local");
    let s = D("chain temp").opt(ok)?.len();
    Some(s)
}

fn try_in_match(ok: bool) -> Result<u32, String> {
    match D("scrutinee").res(ok)? {
        0 => Ok(0),
        n => {
            let _arm = D("arm local");
            Ok(n as u32)
        }
    }
}

fn try_in_loop(stop: usize) -> Result<usize, String> {
    let mut sum = 0;
    for i in 0..4 {
        let _l = D("loop local");
        sum += D("loop temp").res(i != stop)?;
    }
    Ok(sum)
}

fn try_tail(ok: bool) -> Result<usize, String> {
    let _a = D("try_tail local");
    Ok(D("tail temp").res(ok)? + 1)
}

fn return_in_arg(early: bool) -> usize {
    take(D("evaluated arg"), if early { return 99 } else { 1 })
}

fn main() {
    for n in 0..3 {
        println!("nested_return {}", nested_return(n));
    }
    println!("{:?}", try_let(true));
    println!("{:?}", try_let(false));
    println!("{:?}", try_arg(true));
    println!("{:?}", try_arg(false));
    println!("{:?}", try_chain(true));
    println!("{:?}", try_chain(false));
    println!("{:?}", try_in_match(true));
    println!("{:?}", try_in_match(false));
    println!("{:?}", try_in_loop(9));
    println!("{:?}", try_in_loop(2));
    println!("{:?}", try_tail(true));
    println!("{:?}", try_tail(false));
    println!("{}", return_in_arg(false));
    println!("{}", return_in_arg(true));
}
