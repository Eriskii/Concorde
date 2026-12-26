struct Pair<S: Iterator, T = <S as Iterator>::Item>(S, T);
type Duo<T> = Pair<std::iter::Once<T>>;
impl<S: Iterator> Pair<S> {
    fn new() -> Self { loop {} }
}
fn get() -> Duo<f64> { Duo::new() }
fn main() {}
