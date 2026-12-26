fn call<T, F: Fn() -> T>(f: &F) -> T { f() }
fn alias<'a, T, F: Fn() -> T>(f: &'a F) -> (&'a F, T) { (f, f()) }
fn dangling_capture<'a>() -> &'a i32 {
    let local = 1;
    call(&|| &local)
}
fn dangling_nested<'a>(xs: &[i32]) -> Option<&'a i32> {
    let local = 2;
    let f = || &local;
    xs.iter().find_map(|_| Some(call(&f)))
}
fn escaping_closure<'a>() -> (&'a impl Fn() -> i32, i32) {
    let f = || 3;
    alias(&f)
}
fn temporary_borrow(n: i32) -> i32 {
    let pair = alias(&|| n);
    pair.0()
}
fn source<'a, T, F: Fn(&'a i32) -> T>(x: &'a i32, f: &F) -> T { f(x) }
fn dangling_parameter<'a>() -> &'a i32 {
    let local = 4;
    source(&local, &|x| x)
}
fn visible<'s, 'f: 's>(xs: &'f [i32], scratch: &'s mut Vec<i32>) -> impl DoubleEndedIterator<Item = &'f i32> + 's {
    xs.iter().filter(move |x| !scratch.contains(x))
}
fn dangling_item<'a>() -> Option<&'a i32> {
    let local = [1, 2];
    visible(&local, &mut vec![]).rev().find_map(|x| Some(x))
}
fn dangling_back<'a>() -> Option<&'a i32> {
    let local = [3];
    visible(&local, &mut vec![]).next_back()
}
fn escaping_iterator(xs: &[i32]) -> impl Iterator<Item = &i32> {
    let mut scratch = vec![];
    visible(xs, &mut scratch).rev()
}
fn overlapping(xs: &[i32]) -> Option<&i32> {
    let mut scratch = vec![];
    let mut it = visible(xs, &mut scratch).rev();
    scratch.push(9);
    it.next()
}
fn conflicting(xs: &[i32]) -> Option<&i32> {
    let mut scratch = vec![];
    let mut it = visible(xs, &mut scratch).rev();
    let _ = scratch.len();
    it.next()
}
fn tied<'a>(xs: &'a [i32], scratch: &'a mut Vec<i32>) -> impl DoubleEndedIterator<Item = &'a i32> + 'a {
    xs.iter().chain(scratch.iter())
}
fn dangling_tied(xs: &[i32]) -> Option<&i32> {
    let mut scratch = vec![1];
    tied(xs, &mut scratch).rev().next()
}
fn into_first<'a>(xs: impl IntoIterator<Item = &'a i32>) -> Option<&'a i32> { xs.into_iter().next() }
fn dangling_collection<'a>() -> Option<&'a i32> {
    let local = [1, 2, 3];
    into_first(&local)
}
fn dangling_pointer<'a>(id: fn(&i32) -> &i32) -> &'a i32 {
    let local = 5;
    call(&|| id(&local))
}
fn dangling_indirect<'a>() -> &'a i32 {
    let local = 6;
    let g = || &local;
    call(&|| g())
}
fn main() {}
