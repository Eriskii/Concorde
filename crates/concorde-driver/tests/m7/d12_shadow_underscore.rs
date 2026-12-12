//@ editions: 2015 2021 2024
// Shadowing keeps both values to the end of the scope; `let _ = expr` drops a temporary at once and does not move a
// place; `let _x = expr` keeps it to the end of the scope.
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
fn mk(s: &'static str) -> D {
    println!("mk {}", s);
    D(s)
}

fn main() {
    println!("shadow");
    {
        let a = mk("first");
        let a = mk("second");
        println!("a {}", a.0);
    }
    println!("underscore temp");
    {
        let _ = mk("dropped at once");
        println!("after let _");
        let _x = mk("kept");
        println!("after let _x");
        let _y = mk("kept too");
        println!("end of scope");
    }
    println!("underscore place");
    {
        let p = mk("place");
        let _ = p;
        println!("p still here {}", p.0);
    }
    println!("underscore field");
    {
        let t = (mk("t0"), mk("t1"));
        let _ = t.0;
        let (_, ref b) = t;
        println!("b {}", b.0);
    }
    println!("expression statement");
    {
        mk("stmt");
        println!("after stmt");
    }
    println!("underscore in tuple pattern");
    {
        let (_, k) = (mk("u0"), mk("u1"));
        println!("k {}", k.0);
    }
    println!("shadow in nested");
    {
        let s = mk("outer s");
        {
            let s = mk("inner s");
            println!("inner {}", s.0);
        }
        println!("outer {}", s.0);
    }
    println!("end");
}
