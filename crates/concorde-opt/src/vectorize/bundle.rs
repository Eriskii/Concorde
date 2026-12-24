//! Accesses to neighbouring elements that together make up a whole step: the fields of a struct, the channels of a pixel,
//! the elements of a `chunks_exact(4)`. A [`Bundle`] is loaded or stored as a whole.
//!
//! In memory the lanes lie as `x0 y0 z0 w0 x1 y1 ..`. Usually they are taken apart into `x0 x1 ..`, `y0 y1 ..` first
//! and woven together again last. Where all elements of a stored bundle are computed alike, each from its own element of
//! the loaded ones, neither is needed: the same operations on the vectors as they lie do ([`row`]).
//!
//! All loads of a bundle happen in the place of the first, all stores in the place of the last. What they move across
//! must not touch the same bytes.

use concorde_cpu::FxMap;

use super::deps::{size, unordered};
use super::expr::{Graph, Id, Node};
use super::legal::{Access, Check, Plan, Stride};
use crate::ir::{VecBinOp, VecElem};

#[derive(Clone, Debug)]
pub struct Bundle {
    pub store: bool,
    /// Elements per step, 2 to 4.
    pub n: u32,
    pub group: u32,
    /// Offset of element 0 from the group's address.
    pub off: i64,
    pub elem: VecElem,
    /// The access in whose place all of it is done.
    pub at: u32,
    /// The access that stores each element.
    pub stores: [u32; 4],
    /// The stored lanes in the order of memory, if they can be computed that way.
    pub row: Option<Id>,
}

/// Finds the bundles of all used accesses with [`Stride::Every`]. Each of these accesses is in one afterwards.
pub fn find(p: &mut Plan) -> Result<(), &'static str> {
    for i in 0..p.accesses.len() {
        let a = &p.accesses[i];
        let Stride::Every(n) = a.stride else { continue };
        if !a.used {
            continue;
        }
        if a.store && p.graph.at(a.mask) != Node::True {
            return Err("a conditional store to every n-th element");
        }
        let bytes = n as i64 * size(a);
        // One that has room for it: elements 0 to n - 1 lie within `n` elements from the lowest.
        let mut found = None;
        for (b, x) in p.bundles.iter().enumerate() {
            let same = (x.store, x.n, x.group, x.elem.bits()) == (a.store, n, a.group, a.elem.bits());
            let (lo, hi) = members(p, b as u32).fold((a.off, a.off), |(l, h), m| (l.min(m.off), h.max(m.off)));
            let fits = same && hi - lo < bytes && (a.off - x.off) % size(a) == 0;
            let twice = a.store && members(p, b as u32).any(|m| m.off == a.off);
            if !fits || twice {
                continue;
            }
            // A load that cannot get to the first one begins a bundle of its own. (Where the stores end up is not
            // known yet; `order` looks at that.)
            if a.store || may_move(p, i, x.at as usize) {
                found = Some((b, lo));
                break;
            }
        }
        let b = match found {
            Some((b, lo)) => {
                p.bundles[b].off = lo;
                b
            }
            None => {
                let (group, off, elem, store) = (a.group, a.off, a.elem, a.store);
                p.bundles.push(Bundle { store, n, group, off, elem, at: i as u32, stores: [0; 4], row: None });
                p.bundles.len() - 1
            }
        };
        p.accesses[i].bundle = Some(b as u32);
        if p.accesses[i].store {
            p.bundles[b].at = i as u32;
        }
    }
    for b in 0..p.bundles.len() as u32 {
        if !p.bundles[b as usize].store {
            continue;
        }
        let Bundle { n, off, .. } = p.bundles[b as usize];
        let mut stores = [None; 4];
        for (i, a) in p.accesses.iter().enumerate() {
            if a.used && a.bundle == Some(b) {
                stores[((a.off - off) / size(a)) as usize] = Some(i as u32);
            }
        }
        for (to, s) in p.bundles[b as usize].stores.iter_mut().zip(&stores[..n as usize]) {
            *to = s.ok_or("stores with gaps between them")?;
        }
    }
    for b in 0..p.bundles.len() {
        if p.bundles[b].store {
            let Bundle { n, stores, .. } = p.bundles[b];
            let ids: Vec<Id> = stores[..n as usize].iter().map(|&s| p.accesses[s as usize].value.unwrap()).collect();
            p.bundles[b].row = row(p, &ids, 0, &mut Rows::default());
        }
    }
    order(p)
}

/// Every two accesses that change places must not touch the same bytes, one of them a store: finds what has to be
/// checked for that before the loop.
fn order(p: &mut Plan) -> Result<(), &'static str> {
    let place = |i: usize| p.accesses[i].bundle.map_or(i, |b| p.bundles[b as usize].at as usize);
    let mut checks: Vec<Check> = Vec::new();
    for j in 0..p.accesses.len() {
        for i in 0..j {
            let (a, b) = (&p.accesses[i], &p.accesses[j]);
            if a.used && b.used && (a.store || b.store) && place(i) > place(j) {
                checks.extend(unordered(p, a, b).map_err(|()| "accesses that cannot be done together")?);
            }
        }
    }
    for c in checks {
        if !p.checks.contains(&c) {
            p.checks.push(c);
        }
    }
    Ok(())
}

fn members(p: &Plan, b: u32) -> impl Iterator<Item = &Access> {
    p.accesses.iter().filter(move |a| a.used && a.bundle == Some(b))
}

/// Whether the load `i` can be done in the place of the access `to` before it, perhaps with a check before the loop.
fn may_move(p: &Plan, i: usize, to: usize) -> bool {
    (to..i).all(|x| !p.accesses[x].used || !p.accesses[x].store || unordered(p, &p.accesses[x], &p.accesses[i]).is_ok())
}

/// The element of its bundle that access `a` is.
pub fn element(p: &Plan, a: &Access) -> u32 {
    let b = &p.bundles[a.bundle.expect("in a bundle") as usize];
    ((a.off - b.off) / size(a)) as u32
}

/// What [`row`] has found out so far, by its lanes: an operation may have the same operand twice, and so may that one.
type Rows = FxMap<Vec<Id>, Option<Id>>;

/// A node with the lanes `ids[0]` of iteration 0, `ids[1]` of iteration 0, .., `ids[0]` of iteration 1, ..
fn row(p: &mut Plan, ids: &[Id], depth: u32, rows: &mut Rows) -> Option<Id> {
    if let Some(&r) = rows.get(ids) {
        return r;
    }
    let r = new_row(p, ids, depth, rows);
    rows.insert(ids.to_vec(), r);
    r
}

fn new_row(p: &mut Plan, ids: &[Id], depth: u32, rows: &mut Rows) -> Option<Id> {
    if depth > 24 {
        return None;
    }
    if ids.iter().all(|&i| i == ids[0]) && fixed(p, ids[0]) {
        return Some(ids[0]);
    }
    let n: Vec<Node> = ids.iter().map(|&i| p.graph.at(i)).collect();
    // One operand of each.
    let mut sub = |p: &mut Plan, get: &dyn Fn(&Node) -> Option<Id>| {
        let ids: Option<Vec<Id>> = n.iter().map(get).collect();
        row(p, &ids?, depth + 1, rows)
    };
    Some(match n[0] {
        Node::Load { elem, acc } => {
            let bundle = p.accesses[acc as usize].bundle?;
            for (j, n) in n.iter().enumerate() {
                let Node::Load { elem: e, acc } = *n else { return None };
                let a = &p.accesses[acc as usize];
                if a.bundle != Some(bundle) || e != elem || element(p, a) != j as u32 {
                    return None;
                }
            }
            if p.bundles[bundle as usize].n as usize != ids.len() {
                return None;
            }
            p.graph.add(Node::Raw { elem, bundle })
        }
        Node::Const { elem, .. } => {
            let mut vals = [0; 4];
            for (v, n) in vals.iter_mut().zip(&n) {
                match *n {
                    Node::Const { elem: e, bits } if e == elem => *v = bits,
                    _ => return None,
                }
            }
            p.graph.add(Node::Cycle { elem, n: ids.len() as u8, vals })
        }
        Node::Un { elem, op, .. } => {
            let a = sub(p, &|n| match *n {
                Node::Un { elem: e, op: o, a } if (e, o) == (elem, op) => Some(a),
                _ => None,
            })?;
            p.graph.un(elem, op, a)
        }
        Node::Bin { elem, op, a: a0, b: b0 } => {
            let mut sides = Vec::new();
            for (j, n) in n.iter().enumerate() {
                let Node::Bin { elem: e, op: o, a, b } = *n else { return None };
                if (e, o) != (elem, op) {
                    return None;
                }
                // The operands of a commutative operation come in any order.
                let straight = alike(p, a0, a, j) && alike(p, b0, b, j);
                let swap = commutes(op) && !straight && alike(p, a0, b, j) && alike(p, b0, a, j);
                sides.push(if swap { (b, a) } else { (a, b) });
            }
            let (a, b): (Vec<Id>, Vec<Id>) = sides.into_iter().unzip();
            let (a, b) = (row(p, &a, depth + 1, rows)?, row(p, &b, depth + 1, rows)?);
            p.graph.bin(elem, op, a, b)
        }
        Node::Conv { from, to, op, .. } => {
            let a = sub(p, &|n| match *n {
                Node::Conv { from: f, to: t, op: o, a } if (f, t, o) == (from, to, op) => Some(a),
                _ => None,
            })?;
            p.graph.conv(from, to, op, a)
        }
        Node::Select { elem, .. } => {
            let mut part = |p: &mut Plan, k: usize| {
                sub(p, &|n| match *n {
                    Node::Select { elem: e, mask, t, f } if e == elem => Some([mask, t, f][k]),
                    _ => None,
                })
            };
            let (m, t, f) = (part(p, 0)?, part(p, 1)?, part(p, 2)?);
            p.graph.select(elem, m, t, f)
        }
        Node::Cmp { elem, op, .. } => {
            let mut part = |p: &mut Plan, k: usize| {
                sub(p, &|n| match *n {
                    Node::Cmp { elem: e, op: o, a, b } if (e, o) == (elem, op) => Some([a, b][k]),
                    _ => None,
                })
            };
            let (a, b) = (part(p, 0)?, part(p, 1)?);
            p.graph.cmp(elem, op, a, b)
        }
        Node::Not(_) => {
            let a = sub(p, &|n| if let Node::Not(a) = *n { Some(a) } else { None })?;
            p.graph.not(a)
        }
        _ => return None,
    })
}

/// Whether element `j`'s node `b` could stand in a row with element 0's node `a`.
fn alike(p: &Plan, a: Id, b: Id, j: usize) -> bool {
    a == b && fixed(p, a)
        || match (p.graph.at(a), p.graph.at(b)) {
            (Node::Load { acc: x, .. }, Node::Load { acc: y, .. }) => {
                let (x, y) = (&p.accesses[x as usize], &p.accesses[y as usize]);
                x.bundle.is_some() && x.bundle == y.bundle && element(p, y) == j as u32
            }
            (Node::Bin { op: x, .. }, Node::Bin { op: y, .. }) => x == y,
            (x, y) => std::mem::discriminant(&x) == std::mem::discriminant(&y),
        }
}

fn commutes(op: VecBinOp) -> bool {
    use VecBinOp::*;
    matches!(op, Add | Mul | And | Or | Xor | FAdd | FMul | MinS | MaxS | MinU | MaxU | AbsDiffS | AbsDiffU)
}

/// Whether `n` is the same on every iteration.
fn fixed(p: &Plan, n: Id) -> bool {
    let (mut todo, mut seen) = (vec![n], vec![n]);
    while let Some(n) = todo.pop() {
        match p.graph.at(n) {
            Node::Iv { .. } | Node::Acc { .. } | Node::Raw { .. } | Node::Cycle { .. } => return false,
            Node::Load { acc, .. } if p.accesses[acc as usize].stride != Stride::Same => return false,
            node => Graph::operands(node, |o| {
                if !seen.contains(&o) {
                    seen.push(o);
                    todo.push(o);
                }
            }),
        }
    }
    true
}
