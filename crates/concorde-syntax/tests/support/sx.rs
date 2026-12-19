//! Canonical s-expressions: the common form both the GPU AST and `syn`'s AST are printed to before comparing.
//!
//! The vocabulary follows our AST, not syn's: attributes print only their first path segment, doc comments are
//! dropped, `use` trees are flattened to leaves, opaque nodes print as `(opaque N)` where N is the number of leaf
//! tokens (identifiers, literals, punctuation, lifetimes; delimiters and doc comments excluded) they cover.

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum S {
    A(String),
    L(Vec<S>),
}

pub fn a(s: impl Into<String>) -> S {
    S::A(s.into())
}

pub fn d() -> S {
    a("-")
}

pub fn l(items: Vec<S>) -> S {
    S::L(items)
}

/// `(head items...)`
pub fn node(head: &str, mut items: Vec<S>) -> S {
    items.insert(0, a(head));
    S::L(items)
}

pub fn flag(on: bool, name: &str) -> S {
    a(if on { name } else { "-" })
}

pub fn flags_of(fl: u32, pairs: &[(u32, &str)]) -> Vec<S> {
    pairs.iter().filter(|&&(bit, _)| fl & bit != 0).map(|&(_, n)| a(n)).collect()
}

pub fn opt_flags(pairs: &[(bool, &str)]) -> Vec<S> {
    pairs.iter().filter(|&&(on, _)| on).map(|&(_, n)| a(n)).collect()
}

macro_rules! sx {
    ($head:expr $(, $arg:expr)* $(,)?) => {
        node($head, vec![$($arg),*])
    };
}
pub(crate) use sx;

impl std::fmt::Display for S {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            S::A(s) => write!(f, "{s}"),
            S::L(v) => {
                write!(f, "(")?;
                for (i, x) in v.iter().enumerate() {
                    if i > 0 {
                        write!(f, " ")?;
                    }
                    write!(f, "{x}")?;
                }
                write!(f, ")")
            }
        }
    }
}

impl S {
    /// Head atom of a list node.
    pub fn head(&self) -> &str {
        match self {
            S::L(v) => match v.first() {
                Some(S::A(h)) => h,
                _ => "",
            },
            S::A(s) => s,
        }
    }
}

/// Equality where a `verbatim` atom on the syn side (syntax syn cannot parse) matches anything.
pub fn matches(ours: &S, syn: &S) -> bool {
    match (ours, syn) {
        (_, S::A(v)) if v == "verbatim" => true,
        (S::L(xs), S::L(ys)) => xs.len() == ys.len() && xs.iter().zip(ys).all(|(x, y)| matches(x, y)),
        _ => ours == syn,
    }
}

/// Path through two trees to their first difference: `(ours, syn)` subtrees at the divergence and the head names
/// along the way.
pub fn first_diff<'a>(x: &'a S, y: &'a S, trail: &mut Vec<String>) -> Option<(&'a S, &'a S)> {
    if matches(x, y) {
        return None;
    }
    if let (S::L(xs), S::L(ys)) = (x, y)
        && (xs.first() == ys.first() || xs.len() == ys.len())
    {
        trail.push(x.head().to_string());
        for (p, q) in xs.iter().zip(ys) {
            if !matches(p, q) {
                return first_diff(p, q, trail);
            }
        }
    }
    Some((x, y))
}
