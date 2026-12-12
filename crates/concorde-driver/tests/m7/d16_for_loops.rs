//@ editions: 2021 2024
// `for` loops: the iterator is dropped when the loop ends however it ends (`break`, `return`, `?`); items bound to
// `_` are dropped at the end of their iteration; the head's temporaries live to the end of the loop's statement.
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
impl D {
    fn items(&self) -> Vec<D> {
        println!("items of {}", self.0);
        vec![D("i0"), D("i1"), D("i2")]
    }
}
fn v3() -> Vec<D> {
    vec![D("v0"), D("v1"), D("v2")]
}

fn plain() {
    println!("plain");
    for d in v3() {
        println!("item {}", d.0);
    }
    println!("after");
}

fn wildcard() {
    println!("wildcard");
    for _ in v3() {
        println!("body");
    }
    println!("after");
}

fn breaks() {
    println!("breaks");
    for d in v3() {
        if d.0 == "v1" {
            println!("break at {}", d.0);
            break;
        }
        println!("item {}", d.0);
    }
    println!("after");
}

fn returns() -> u32 {
    println!("returns");
    let _l = D("fn local");
    for d in v3() {
        let _b = D("body local");
        if d.0 == "v1" {
            println!("return at {}", d.0);
            return 1;
        }
    }
    0
}

fn tries() -> Option<u32> {
    println!("tries");
    for d in v3() {
        let n = if d.0 == "v1" { None } else { Some(1) };
        n?;
        println!("item {}", d.0);
    }
    Some(0)
}

fn head_temps() {
    println!("head_temps");
    for d in D("head temp").items() {
        println!("item {}", d.0);
    }
    println!("after");
}

fn by_ref() {
    println!("by_ref");
    let v = v3();
    for d in &v {
        println!("item {}", d.0);
    }
    for d in v.iter().rev() {
        println!("rev {}", d.0);
    }
    println!("after");
}

fn ranges() {
    println!("ranges");
    for i in 0..2 {
        let _l = D("range body");
        if i == 1 {
            continue;
        }
        println!("i {}", i);
    }
    println!("after");
}

fn main() {
    plain();
    wildcard();
    breaks();
    println!("returned {}", returns());
    println!("tried {:?}", tries());
    head_temps();
    by_ref();
    ranges();
}
