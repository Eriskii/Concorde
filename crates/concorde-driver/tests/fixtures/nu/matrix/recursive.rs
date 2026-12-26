struct Pair<S: Iterator, T = <S as Iterator>::Item>(S, T);
type Duo<T> = Pair<std::iter::Once<Vec<T>>, T>;
impl<S: Iterator> Pair<S> {
    fn new() -> Self { loop {} }
}
fn get() { let _ = Duo::new(); }
fn main() {}
