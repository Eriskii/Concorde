// A closure bound by a `let` without a type takes its kind from its body, not from the bounds it is used with later:
// used through `&mut c` with an `F: FnMut` bound first, it is still `Fn`, so it can become a `Box<dyn Fn>` (whose
// vtable had a null `call` slot: a segfault).
fn apply<F: FnMut(u32) -> u32>(mut f: F) -> u32 {
    f(1) + f(2)
}

fn once<F: FnOnce() -> String>(f: F) -> String {
    f()
}

fn main() {
    let k = 10;
    let mut c = |x: u32| x + k;
    let v: Vec<u32> = [1u32, 2].iter().map(|x| *x).map(&mut c).collect();
    println!("{v:?} {}", apply(&mut c));
    let b: Box<dyn Fn(u32) -> u32> = Box::new(c);
    println!("{} {}", apply(&b), b(5));

    let s = String::from("hi");
    let g = || s.clone() + "!";
    println!("{}", once(&g));
    let h: &dyn Fn() -> String = &g;
    println!("{} {}", h(), once(g));

    let mut n = 0;
    let mut inc = (|| n += 1);
    apply(&mut |x| {
        inc();
        x
    });
    println!("{n}");
}
