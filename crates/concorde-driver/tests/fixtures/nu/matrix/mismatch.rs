struct Pair<S: Iterator, T = <S as Iterator>::Item>(S, T);
type Duo<T> = Pair<std::iter::Once<T>>;
impl<S: Iterator> Pair<S> {
    fn new(_: S::Item) -> Self { loop {} }
}
fn get() -> Duo<f64> { Duo::new(1_f32) }
fn main() {}
