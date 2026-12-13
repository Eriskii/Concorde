//@ editions: 2021 2024
// A `let` initializer in parentheses (a macro's `$e:expr` fragment comes in invisible ones) is the expression
// itself: `let _ = (temp().1);` drops `temp()` at the end of the statement, `let r = (&temp());` extends it to the
// block (the parentheses made every temporary under them extended, tests/ui `let-else/let-else-drop-order.rs`). A
// field read by value in an extending expression (`let v = (temp().1, 2);`) drops `temp()` with the statement too;
// under a `&` (`let r = &temp().1;`) it is extended.
struct D(&'static str, u32);

impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

fn mk(s: &'static str) -> D {
    D(s, 7)
}

macro_rules! let_construct {
    ($arg:pat, $exp:expr) => {{
        let $arg = $exp;
        println!("body");
    }};
}

fn main() {
    {
        let _ = (mk("paren field").1);
        println!("after paren field");
    }
    {
        let _v = ((mk("double paren").1));
        println!("after double paren");
    }
    {
        let r = (&mk("paren ref"));
        println!("after paren ref {}", r.1);
    }
    {
        let r = (&mk("paren ref field").1);
        println!("after paren ref field {}", r);
    }
    let_construct!(_, mk("macro _").1);
    let_construct!(_v, mk("macro _v").1);
    {
        let v = (mk("tuple field").1, 2);
        println!("after tuple field {:?}", v);
    }
    {
        let v = [mk("array field").1];
        println!("after array field {:?}", v);
    }
    loop {
        let (7, _) = (mk("let else tuple").1, 77) else { break };
        println!("let else body");
        break;
    }
    {
        let r = &mk("ref field").1;
        println!("after ref field {}", r);
    }
    {
        let r = (&mk("tuple ref field").1, 3);
        println!("after tuple ref field {:?}", r);
    }
    let_construct!(_v, &mk("macro ref").1);
    let_construct!(_, (mk("macro tuple"), 1).1);
    println!("end");
}
