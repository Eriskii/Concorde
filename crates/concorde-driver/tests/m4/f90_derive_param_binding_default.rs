// A derive on a type whose parameter has a bound with an associated-type binding and a default (petgraph's
// `MatrixGraph<N, E, Ty = Directed, Null: Nullable<Wrapped = E> = Option<E>, Ix = DefaultIx>`): the derive cut the
// declaration at the binding's `=` ("in `gparams`: expected one of gt").
pub trait Nullable: Default {
    type Wrapped;
    fn get(&self) -> Option<&Self::Wrapped>;
}
impl<T> Nullable for Option<T> {
    type Wrapped = T;
    fn get(&self) -> Option<&T> {
        self.as_ref()
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix<N, E, Null: Nullable<Wrapped = E> = Option<E>, F: Fn(u8) -> u8 = fn(u8) -> u8, const K: usize = 2> {
    cells: Vec<Null>,
    nodes: Vec<N>,
    f: Option<F>,
    k: [u8; K],
}
fn double(x: u8) -> u8 {
    x * 2
}
fn main() {
    let m: Matrix<&str, u32> = Matrix { cells: vec![Some(1), None, Some(3)], nodes: vec!["a"], f: Some(double), k: [0; 2] };
    let c = m.clone();
    println!("{:?} {:?} {}", c.cells.iter().map(|x| x.get()).collect::<Vec<_>>(), c.nodes, (c.f.unwrap())(21));
    println!("{}", c.cells == m.cells);
}
