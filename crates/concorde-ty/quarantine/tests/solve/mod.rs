//! Shared helpers of the solver tests.
#![allow(dead_code)]

use concorde_resolve::harness::stdgraph;
use concorde_ty::Lowered;
use concorde_ty::dump::Dump;
use concorde_ty::harness::World;
use std::collections::HashMap;

/// A world with the whole std graph, lowered, and the def paths by name.
pub struct Fixture {
    pub w: World,
    pub names: HashMap<String, Vec<u32>>,
}

pub fn std_world() -> World {
    World::new(stdgraph::std_graph(None)).unwrap()
}

impl Fixture {
    pub fn paths(w: &World, l: &Lowered) -> HashMap<String, Vec<u32>> {
        let d = Dump::new(&w.corpus, &w.r, l, Default::default());
        let mut names: HashMap<String, Vec<u32>> = HashMap::new();
        for def in &d.defs {
            if def.node != u32::MAX && def.kind != concorde_resolve::consts::dk::MACRO {
                names.entry(d.path(def.id)).or_default().push(def.id);
            }
        }
        names
    }
}

pub fn def(names: &HashMap<String, Vec<u32>>, path: &str) -> u32 {
    let v = names.get(path).unwrap_or_else(|| panic!("no def {path}"));
    assert_eq!(v.len(), 1, "ambiguous def {path}: {v:?}");
    v[0]
}

/// std plus the crate `tests/solve_crates/<file>` named `user` (edition 2024, depends on core, alloc and std).
pub fn user_world(file: &str) -> World {
    let mut specs = stdgraph::std_graph(None);
    let idx = |n: &str| specs.iter().position(|c| c.name == n).unwrap();
    let deps: Vec<(String, usize)> = ["core", "alloc", "std"].iter().map(|n| (n.to_string(), idx(n))).collect();
    specs.push(concorde_resolve::harness::CrateSpec {
        name: "user".into(),
        root: std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/solve_crates").join(file),
        edition: 2024,
        deps,
        features: vec![],
        cfgs: vec![],
        debug_assertions: true,
        no_core: false,
        no_std: false,
    });
    World::new(specs).unwrap()
}
