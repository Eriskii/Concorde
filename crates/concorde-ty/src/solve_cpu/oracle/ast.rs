//! The AST of parsed oracle types: nodes, the def-path resolution trait, and the primitive type names.

use crate::consts::ty;
use std::collections::HashMap;

/// Resolution of def paths: ADTs and foreign types, traits and fns, assoc items by `trait path::Name`.
pub trait Paths {
    fn adt(&self, path: &str) -> Option<(u32, bool)>;
    fn def(&self, path: &str) -> Option<u32>;
    /// A closure type by its text `{closure PATH<PARENT ARGS>}`: (stand-in def, kind 0..2, sig text, upvars text).
    fn closure(&self, text: &str) -> Option<(u32, u32, String, String)>;
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Node {
    Leaf(u32),
    /// A const generic argument / array length: `(rendered text, value, is_bool)`.
    Const(u64, bool),
    Unsupported(&'static str),
    /// kind, payload `a` child (Ref, Ptr, Slice)
    One(u32, usize),
    Array(usize, usize),
    Tuple(Vec<usize>),
    FnPtr(u32, Vec<usize>, usize),
    Adt(u32, Vec<usize>),
    Foreign(u32),
    FnDef(u32, Vec<usize>),
    Proj(u32, Vec<usize>),
    Dyn {
        principal: u32,
        autos: Vec<u32>,
        args: Vec<usize>,
        binds: Vec<(u32, usize)>,
    },
    /// `(stand-in def, kind, parent args, signature, upvars)`
    Closure(u32, u32, Vec<usize>, usize, usize),
}

#[derive(Default)]
pub struct Ast {
    pub nodes: Vec<Node>,
    index: HashMap<Node, usize>,
    /// Paths that did not resolve to a def of the world, with their use counts.
    pub missing: HashMap<String, usize>,
}

impl Ast {
    pub(super) fn add(&mut self, n: Node) -> usize {
        if let Some(&i) = self.index.get(&n) {
            return i;
        }
        self.nodes.push(n.clone());
        self.index.insert(n, self.nodes.len() - 1);
        self.nodes.len() - 1
    }
}

pub const PRIMS: [(&str, u32); 19] = [
    ("bool", ty::BOOL),
    ("char", ty::CHAR),
    ("str", ty::STR),
    ("i8", ty::INT0),
    ("i16", ty::INT0 + 1),
    ("i32", ty::INT0 + 2),
    ("i64", ty::INT0 + 3),
    ("i128", ty::INT0 + 4),
    ("isize", ty::INT0 + 5),
    ("u8", ty::UINT0),
    ("u16", ty::UINT0 + 1),
    ("u32", ty::UINT0 + 2),
    ("u64", ty::UINT0 + 3),
    ("u128", ty::UINT0 + 4),
    ("usize", ty::UINT0 + 5),
    ("f16", ty::FLOAT0),
    ("f32", ty::FLOAT0 + 1),
    ("f64", ty::FLOAT0 + 2),
    ("f128", ty::FLOAT0 + 3),
];
