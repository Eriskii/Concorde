// `dyn Trait<Assoc = T>` written in a body (casts, annotations, `Item = _`), `for<'a>` binders in a body's types
// (fn pointers, `dyn for<'r> FnMut`), and a trait's own type parameter in a default method's env (TYPES.md rule 76:
// `T: Clone` holds for the `T` that `self.get()` returns).
use std::fmt::Debug;

trait Getter<T: Clone> {
    fn get(&self) -> T;
    fn get2(&self) -> (T, T) {
        let x = self.get();
        (x.clone(), x.clone())
    }
}

impl Getter<isize> for isize {
    fn get(&self) -> isize {
        *self
    }
}

impl<T: Clone> Getter<T> for Option<T> {
    fn get(&self) -> T {
        self.as_ref().unwrap().clone()
    }
}

trait Shape {
    type Unit: Debug;
    fn area(&self) -> Self::Unit;
}

struct Sq(u32);

impl Shape for Sq {
    type Unit = u32;
    fn area(&self) -> u32 {
        self.0 * self.0
    }
}

fn call<T>(s: T, functions: &Vec<for<'n> fn(&'n T)>) {
    for function in functions {
        function(&s);
    }
}

fn show(x: &u8) {
    println!("show {x}");
}

fn main() {
    println!("{:?} {:?}", 3.get2(), Some("hi".to_string()).get2());

    let mut it = vec![137u32, 138].into_iter();
    let itr: &mut std::vec::IntoIter<u32> = &mut it;
    println!("{:?}", (itr as &mut dyn Iterator<Item = u32>).next());
    let b: Box<dyn Iterator<Item = _>> = Box::new(vec!['a', 'b'].into_iter());
    println!("{:?}", b.collect::<String>());
    let shapes: Vec<Box<dyn Shape<Unit = u32>>> = vec![Box::new(Sq(3)), Box::new(Sq(4))];
    println!("{:?}", shapes.iter().map(|s| s.area()).sum::<u32>());
    let e: &dyn DoubleEndedIterator<Item = i32> = &(1..4);
    println!("{:?}", e.size_hint());

    let fs: Vec<for<'u> fn(&'u u8)> = vec![show];
    call(7u8, &fs);
    let mut total = 0usize;
    {
        let mut g: Box<dyn for<'r> FnMut(&'r usize) + '_> = Box::new(|x| total += *x);
        g(&5);
        g(&6);
    }
    println!("{total}");
    let h: for<'a> fn(&'a str) -> &'a str = str::trim;
    println!("[{}]", h("  x  "));
}
