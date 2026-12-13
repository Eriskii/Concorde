//@ edition: 2015
// Edition 2015's identifiers that later editions reserve (tests/ui try-block/try-is-identifier-edition2015.rs,
// macros/try-macro.rs): `try`, `async`, `await` and `dyn` as names, `try!` as a macro, `x.await` as a field, and
// `dyn` as a trait object only where a bound follows (`dyn::f()` is a path).
#![allow(non_camel_case_types, deprecated)]

mod dyn {
    pub fn f() -> u32 {
        7
    }
}

trait Tr {
    fn get(&self) -> u32;
}

struct S(u32);

impl Tr for S {
    fn get(&self) -> u32 {
        self.0
    }
}

struct await {
    async: u32,
    await: u32,
}

fn try() -> Result<u32, String> {
    let x: u32 = try!("12".parse::<u32>().map_err(|e| e.to_string()));
    Ok(x + 1)
}

fn sum(dyn: &dyn Tr, b: Box<dyn Tr + 'static>) -> u32 {
    dyn.get() + b.get()
}

fn main() {
    let r = try().unwrap();
    let try = 2;
    let async = 3;
    let a = await { async: 4, await: 5 };
    println!("{} {} {} {} {}", try, async, a.async, a.await, r);
    println!("{}", sum(&S(5), Box::new(S(6))));
    let t: &dyn Tr = &S(8);
    println!("{} {}", dyn::f(), t.get());
    let e: Result<u32, String> = (|| {
        let v: u32 = try!(Err("bad".to_string()));
        Ok(v)
    })();
    println!("{:?}", e);
}
