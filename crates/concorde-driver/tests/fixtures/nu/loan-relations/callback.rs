use std::ops::ControlFlow;

struct Node(i32);
trait Visit {
    fn visit<'a, T, F>(&'a self, fallback: &'a Node, f: &F) -> Option<T>
    where F: Fn(&'a Node) -> ControlFlow<Option<T>>;
}
impl Visit for Node {
    fn visit<'a, T, F>(&'a self, fallback: &'a Node, f: &F) -> Option<T>
    where F: Fn(&'a Node) -> ControlFlow<Option<T>> {
        match f(self) {
            ControlFlow::Break(x) => x,
            ControlFlow::Continue(()) => f(fallback).break_value().flatten(),
        }
    }
}
fn choose<'a>(n: &'a Node, fallback: &'a Node, cutoff: i32) -> ControlFlow<Option<&'a Node>> {
    ControlFlow::Break(Some(if n.0 >= cutoff { n } else { fallback }))
}
fn inline<'a>(x: &'a Node, y: &'a Node, cutoff: i32) -> Option<&'a Node> {
    x.visit(y, &|n| choose(n, y, cutoff))
}
fn saved<'a>(x: &'a Node, y: &'a Node, cutoff: i32) -> Option<&'a Node> {
    let item = x.visit(y, &|n: &Node| choose(n, y, cutoff)).or_else(|| Some(x));
    item
}
fn nested<'a>(xs: &'a [Node], y: &'a Node, cutoff: i32) -> Option<&'a Node> {
    let cb = |n| choose(n, y, cutoff);
    xs.iter().find_map(|x| Some(x).and_then(|n| n.visit(y, &cb)))
}
fn main() {
    let xs = [Node(4)];
    let y = Node(9);
    println!("{} {} {}", inline(&xs[0], &y, 0).unwrap().0, saved(&xs[0], &y, 5).unwrap().0, nested(&xs, &y, 0).unwrap().0);
}
