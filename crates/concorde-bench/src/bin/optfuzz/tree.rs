//! A program as a tree of text: what `gen` builds, `reduce` cuts down and rustc reads.
use std::collections::BTreeSet;

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x5DEE_CE66_D1CE_4E5B)
    }

    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    pub fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }

    pub fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len())]
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum T {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    I128,
    U128,
    Isize,
    Usize,
    Bool,
    F32,
    F64,
}

pub const INTS: [T; 12] =
    [T::I8, T::U8, T::I16, T::U16, T::I32, T::U32, T::I64, T::U64, T::I128, T::U128, T::Isize, T::Usize];

impl T {
    pub fn name(self) -> &'static str {
        match self {
            T::I8 => "i8",
            T::U8 => "u8",
            T::I16 => "i16",
            T::U16 => "u16",
            T::I32 => "i32",
            T::U32 => "u32",
            T::I64 => "i64",
            T::U64 => "u64",
            T::I128 => "i128",
            T::U128 => "u128",
            T::Isize => "isize",
            T::Usize => "usize",
            T::Bool => "bool",
            T::F32 => "f32",
            T::F64 => "f64",
        }
    }

    pub fn bits(self) -> u32 {
        match self {
            T::I8 | T::U8 | T::Bool => 8,
            T::I16 | T::U16 => 16,
            T::I32 | T::U32 | T::F32 => 32,
            T::I128 | T::U128 => 128,
            _ => 64,
        }
    }

    pub fn signed(self) -> bool {
        matches!(self, T::I8 | T::I16 | T::I32 | T::I64 | T::I128 | T::Isize)
    }

    pub fn float(self) -> bool {
        matches!(self, T::F32 | T::F64)
    }

    pub fn int(self) -> bool {
        !self.float() && self != T::Bool
    }
}

/// What the reducer may do with a node.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// Put a literal, or a part of the same type, in its place.
    Expr(T),
    /// Take it out, or put one of its blocks in its place.
    Stmt,
    Block,
    /// Only change its parts.
    Fixed,
}

#[derive(Clone, Debug)]
pub enum Part {
    Text(String),
    Node(Node),
}

#[derive(Clone, Debug)]
pub struct Node {
    pub kind: Kind,
    pub parts: Vec<Part>,
}

impl Node {
    /// `template` with each `@` replaced by the next of `parts`.
    pub fn new(kind: Kind, template: &str, parts: impl IntoIterator<Item = Node>) -> Node {
        let mut out = vec![];
        let mut parts = parts.into_iter();
        for (i, text) in template.split('@').enumerate() {
            if i > 0 {
                out.push(Part::Node(parts.next().unwrap_or_else(|| panic!("too few parts for `{template}`"))));
            }
            if !text.is_empty() {
                out.push(Part::Text(text.into()));
            }
        }
        assert!(parts.next().is_none(), "too many parts for `{template}`");
        Node { kind, parts: out }
    }

    pub fn block(stmts: Vec<Node>) -> Node {
        let mut parts = vec![Part::Text("{\n".into())];
        parts.extend(stmts.into_iter().map(Part::Node));
        parts.push(Part::Text("}".into()));
        Node { kind: Kind::Block, parts }
    }

    pub fn write(&self, out: &mut String) {
        for p in &self.parts {
            match p {
                Part::Text(t) => out.push_str(t),
                Part::Node(n) => n.write(out),
            }
        }
        if self.kind == Kind::Stmt {
            out.push('\n');
        }
    }

    pub fn text(&self) -> String {
        let mut s = String::new();
        self.write(&mut s);
        s
    }

    pub fn kids(&self) -> impl Iterator<Item = &Node> {
        self.parts.iter().filter_map(|p| match p {
            Part::Node(n) => Some(n),
            Part::Text(_) => None,
        })
    }

    /// The node `path` leads to; each step counts the child nodes.
    pub fn at_mut(&mut self, path: &[usize]) -> &mut Node {
        let Some((&k, rest)) = path.split_first() else { return self };
        let kid = self.parts.iter_mut().filter_map(|p| match p {
            Part::Node(n) => Some(n),
            Part::Text(_) => None,
        });
        kid.into_iter().nth(k).expect("a path into this tree").at_mut(rest)
    }

    /// All paths of the tree, parents first.
    pub fn paths(&self) -> Vec<Vec<usize>> {
        fn walk(n: &Node, path: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
            out.push(path.clone());
            for (i, k) in n.kids().enumerate() {
                path.push(i);
                walk(k, path, out);
                path.pop();
            }
        }
        let mut out = vec![];
        walk(self, &mut vec![], &mut out);
        out
    }
}

/// One item of the program: a function, or a type with its impls. Printed if something that is printed names it.
#[derive(Clone, Debug)]
pub struct Item {
    pub name: String,
    pub node: Node,
}

#[derive(Clone, Debug)]
pub struct Program {
    pub items: Vec<Item>,
    /// The statements of `main`.
    pub tests: Vec<Node>,
}

fn words(s: &str) -> impl Iterator<Item = &str> {
    s.split(|c: char| !c.is_alphanumeric() && c != '_').filter(|w| !w.is_empty())
}

impl Program {
    /// The items `main` reaches, by index.
    pub fn used(&self) -> BTreeSet<usize> {
        let texts: Vec<String> = self.items.iter().map(|i| i.node.text()).collect();
        let mut used = BTreeSet::new();
        let mut work: Vec<String> = self.tests.iter().map(Node::text).collect();
        while let Some(text) = work.pop() {
            for w in words(&text) {
                for (i, item) in self.items.iter().enumerate() {
                    if item.name == w && used.insert(i) {
                        work.push(texts[i].clone());
                    }
                }
            }
        }
        used
    }

    pub fn text(&self) -> String {
        let mut s = String::from(super::prelude::HEAD);
        for i in self.used() {
            self.items[i].node.write(&mut s);
            s.push('\n');
        }
        s.push_str("fn main() {\nstart();\n");
        for t in &self.tests {
            t.write(&mut s);
        }
        s.push_str("finish();\n}\n");
        s
    }
}
