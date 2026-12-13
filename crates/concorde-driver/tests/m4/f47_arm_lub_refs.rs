// The arms of an `if` / `match` without an expected type meet in rustc's `CoerceMany` order (TYPES.md rule 327): a
// later reference arm that the earlier arms coerce to becomes the type, and the earlier arms are deref-coerced or
// unsized to it (`if c { &s() } else { "" }` is `&str`; it typed `s()` as `str` and crashed). libtest's
// `#[should_panic]` reporting has `if .. { &format!(..) } else { "" }`.
use std::fmt::Debug;

fn s(n: u32) -> String {
    format!("s{n}")
}

fn v() -> Vec<u8> {
    vec![1, 2, 3]
}

trait Speak {
    fn speak(&self) -> String;
}
struct Dog;
impl Speak for Dog {
    fn speak(&self) -> String {
        "woof".into()
    }
}
struct Cat(u8);
impl Speak for Cat {
    fn speak(&self) -> String {
        format!("meow{}", self.0)
    }
}

fn main() {
    for c in [true, false] {
        let a = if c { &s(1) } else { "" };
        let b = if !c { "lit" } else { &s(2) };
        let m = match c {
            true => &format!("f{}", 3),
            false => "none",
        };
        println!("{a:?} {b:?} {m:?} {} {}", a.len(), m.len());
        let owned = s(4);
        let k = if c { "lit" } else { &owned };
        let l = match c {
            false => "lit",
            true => &owned,
        };
        println!("{k} {l}");
        let arr = [7u8, 8, 9];
        let sl: &[u8] = &[4, 5];
        let x = if c { &v() } else { sl };
        let y = if c { &arr } else { sl };
        println!("{x:?} {y:?} {}", x.len() + y.len());
        let boxed = Box::new(5u32);
        let r = if c { &boxed } else { &boxed };
        println!("{r}");
        let d = Dog;
        let cat = Cat(2);
        let sp = match c {
            true => &d,
            false => &cat as &dyn Speak,
        };
        println!("{}", sp.speak());
        let dbg: &dyn Debug = if c { &1u8 } else { &"two" };
        println!("{dbg:?}");
        let mut owned = String::from("m");
        let mut other = String::from("o");
        let w: &mut String = if c { &mut owned } else { &mut other };
        w.push('!');
        println!("{owned} {other}");
    }
}
