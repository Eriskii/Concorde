fn invoke<T, F: Fn() -> T>(f: &F) -> T { f() }
fn returned(x: &i32) -> &i32 { invoke(&|| x) }
fn used(x: &i32) -> i32 {
    let y = invoke(&|| x);
    *y
}
fn run_mut<T, F: FnMut() -> T>(f: &mut F) -> T { f() }
fn counted(x: &i32) -> &i32 {
    let mut n = 0;
    let y = run_mut(&mut || { n += 1; x });
    assert_eq!(n, 1);
    y
}
fn selected<'s, 'f: 's>(xs: &'f [i32], n: &'s i32) -> impl DoubleEndedIterator<Item = &'f i32> + 's {
    xs.iter().filter(move |x| **x != *n)
}
fn back(xs: &[i32], n: i32) -> Option<&i32> { selected(xs, &n).next_back() }
fn reversed(xs: &[i32], n: i32) -> Option<&i32> { selected(xs, &n).rev().next() }
fn wrapped(xs: &[i32], n: i32) -> Option<&i32> {
    let it = selected(xs, &n);
    it.rev().skip(1).take(2).next()
}
fn independent<'a>(f: impl Fn(&i32) -> &'a i32) -> &'a i32 {
    let local = 3;
    f(&local)
}
fn ignores(x: &i32) -> &i32 {
    let local = 4;
    let f = |_: &i32| x;
    f(&local)
}
struct Site<'a> { seed: &'a str, contexts: Vec<&'a str> }
impl Site<'_> {
    fn contexts<'a>(chain: &[&'a str], site: &Site<'a>) -> Vec<&'a str> {
        vec![chain[0], site.seed]
    }
    fn build(seed: &str) -> Site<'_> {
        let chain = vec![seed];
        let mut site = Site { seed, contexts: vec![] };
        site.contexts = Self::contexts(&chain, &site);
        site
    }
    fn literal(needle: impl AsRef<str>, seed: &str) -> Site<'_> {
        let _ = needle;
        Self::build(seed)
    }
    fn new(needle: impl AsRef<str>, seed: &str) -> Site<'_> {
        Self::literal(needle.as_ref().trim(), seed)
    }
}
fn flag(seed: &str, long: String) -> Result<&str, String> {
    let lookup = |name: &str| (name == seed).then_some(seed);
    lookup(&long).ok_or(long)
}
fn main() {
    let xs = [1, 2, 3];
    assert_eq!(*independent(|_| &xs[0]), 1);
    assert_eq!(*ignores(&xs[1]), 2);
    assert_eq!(Site::new(" text ", "seed").contexts, ["seed", "seed"]);
    assert_eq!(flag("name", "name".to_string()).unwrap(), "name");
    println!("{} {} {} {:?} {:?} {:?}", returned(&xs[0]), used(&xs[1]), counted(&xs[2]), back(&xs, 2), reversed(&xs, 2), wrapped(&xs, 2));
}
