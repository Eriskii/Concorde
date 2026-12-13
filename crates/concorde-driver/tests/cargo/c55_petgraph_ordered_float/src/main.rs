use ordered_float::{NotNan, OrderedFloat};
use petgraph::algo::{dijkstra, is_cyclic_directed, toposort, kosaraju_scc, min_spanning_tree};
use petgraph::data::FromElements;
use petgraph::dot::{Config, Dot};
use petgraph::graph::{DiGraph, UnGraph};
use petgraph::visit::{Bfs, Dfs};

fn main() {
    let mut fs = vec![OrderedFloat(3.5), OrderedFloat(f64::NAN), OrderedFloat(-1.0), OrderedFloat(0.0)];
    fs.sort();
    println!("{:?}", fs);
    let n = NotNan::new(2.5).unwrap() + 1.0;
    println!("{n} {:?}", NotNan::new(f64::NAN).is_err());
    let mut g = DiGraph::<&str, u32>::new();
    let a = g.add_node("a");
    let b = g.add_node("b");
    let c = g.add_node("c");
    let d = g.add_node("d");
    g.extend_with_edges([(a, b, 4), (a, c, 1), (c, b, 2), (b, d, 5), (c, d, 8)]);
    let dist = dijkstra(&g, a, None, |e| *e.weight());
    let mut dv: Vec<_> = dist.iter().map(|(k, v)| (g[*k], *v)).collect();
    dv.sort();
    println!("{:?}", dv);
    println!("{:?}", toposort(&g, None).map(|v| v.iter().map(|i| g[*i]).collect::<Vec<_>>()));
    println!("cyclic {}", is_cyclic_directed(&g));
    let mut bfs = Bfs::new(&g, a);
    let mut order = vec![];
    while let Some(nx) = bfs.next(&g) {
        order.push(g[nx]);
    }
    println!("bfs {:?}", order);
    let mut dfs = Dfs::new(&g, a);
    let mut order = vec![];
    while let Some(nx) = dfs.next(&g) {
        order.push(g[nx]);
    }
    println!("dfs {:?}", order);
    g.add_edge(d, a, 1);
    println!("scc {:?}", kosaraju_scc(&g).iter().map(|s| s.len()).collect::<Vec<_>>());
    let u = UnGraph::<(), f32>::from_edges([(0, 1, 2.0), (1, 2, 1.0), (0, 2, 0.5), (2, 3, 3.0)]);
    let mst = UnGraph::<(), f32>::from_elements(min_spanning_tree(&u));
    println!("mst edges {}", mst.edge_count());
    println!("{:?}", Dot::with_config(&g, &[Config::EdgeNoLabel]));
}
