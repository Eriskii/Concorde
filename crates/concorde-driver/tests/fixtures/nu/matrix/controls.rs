struct Pair<S: Iterator, T = <S as Iterator>::Item>(S, T);
type Duo<T> = Pair<std::iter::Once<T>>;
impl<S: Iterator> Pair<S> {
    fn new(_: S::Item) -> Self { loop {} }
}
fn explicit() -> Duo<f64> { Duo::<f64>::new(1.0) }
fn generic<T>(x: T) -> Duo<T> { Duo::new(x) }
fn direct<T>(x: T) -> Duo<T> { Pair::new(x) }

// Repeated impl parameter match needs prefix normalization before probe.
impl<T> Pair<std::iter::Once<T>, T> {
    fn specialized() -> Self { loop {} }
}
fn repeated() -> Duo<u8> { Duo::specialized() }
fn main() {}
