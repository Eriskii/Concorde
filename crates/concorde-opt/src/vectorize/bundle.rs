//! Accesses to neighbouring elements that together make up a whole step: the fields of a struct, the channels of a pixel,
//! the elements of a `chunks_exact(4)`. A [`Bundle`] is loaded or stored as a whole.
//!
//! In memory the lanes lie as `x0 y0 z0 w0 x1 y1 ..`. Usually they are taken apart into `x0 x1 ..`, `y0 y1 ..` first
//! and woven together again last. Where all elements of a stored bundle are computed alike, each from its own element of
//! the loaded ones, neither is needed: the same operations on the vectors as they lie do ([`row`]).
//!
//! All loads of a bundle happen in the place of the first, all stores in the place of the last. What they move across
//! must not touch the same bytes.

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
            // (Stores move once the last one is known.)
            let checks = if a.store { Some(Vec::new()) } else { moves(p, i, x.at as usize, b as u32) };
            if let Some(c) = checks {
                found = Some((b, lo, c));
                break;
            }
        }
        let b = match found {
            Some((b, lo, checks)) => {
                p.bundles[b].off = lo;
                add(p, checks);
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
        let Bundle { n, off, at, .. } = p.bundles[b as usize];
        let mut stores = [None; 4];
        for i in 0..p.accesses.len() {
            let a = &p.accesses[i];
            if a.used && a.bundle == Some(b) {
                stores[((a.off - off) / size(a)) as usize] = Some(i as u32);
                let checks = moves(p, i, at as usize, b).ok_or("stores that cannot be done together")?;
                add(p, checks);
            }
        }
        for j in 0..n as usize {
            p.bundles[b as usize].stores[j] = stores[j].ok_or("stores with gaps between them")?;
        }
    }
    for b in 0..p.bundles.len() {
        if p.bundles[b].store {
            let Bundle { n, stores, .. } = p.bundles[b];
            let ids: Vec<Id> = stores[..n as usize].iter().map(|&s| p.accesses[s as usize].value.unwrap()).collect();
            p.bundles[b].row = row(p, &ids, 0);
        }
    }
    Ok(())
}

fn members(p: &Plan, b: u32) -> impl Iterator<Item = &Access> {
    p.accesses.iter().filter(move |a| a.used && a.bundle == Some(b))
}

/// What has to be known before the loop so that access `i` of bundle `b` may be done in the place of access `to`; `None`
/// if it may not.
fn moves(p: &Plan, i: usize, to: usize, b: u32) -> Option<Vec<Check>> {
    let mut checks = Vec::new();
    for x in i.min(to)..=i.max(to) {
        let (a, o) = (&p.accesses[i], &p.accesses[x]);
        if x != i && o.used && o.bundle != Some(b) && (a.store || o.store) {
            checks.extend(unordered(p, a, o).ok()?);
        }
    }
    Some(checks)
}

fn add(p: &mut Plan, checks: Vec<Check>) {
    for c in checks {
        if !p.checks.contains(&c) {
            p.checks.push(c);
        }
    }
}

/// The element of its bundle that access `a` is.
pub fn element(p: &Plan, a: &Access) -> u32 {
    let b = &p.bundles[a.bundle.expect("in a bundle") as usize];
    ((a.off - b.off) / size(a)) as u32
}

/// A node with the lanes `ids[0]` of iteration 0, `ids[1]` of iteration 0, .., `ids[0]` of iteration 1, ..
fn row(p: &mut Plan, ids: &[Id], depth: u32) -> Option<Id> {
    if depth > 24 {
        return None;
    }
    if ids.iter().all(|&i| i == ids[0]) && fixed(p, ids[0]) {
        return Some(ids[0]);
    }
    let n: Vec<Node> = ids.iter().map(|&i| p.graph.at(i)).collect();
    // One operand of each.
    let sub = |p: &mut Plan, get: &dyn Fn(&Node) -> Option<Id>| {
        let ids: Option<Vec<Id>> = n.iter().map(get).collect();
        row(p, &ids?, depth + 1)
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
            let (a, b) = (row(p, &a, depth + 1)?, row(p, &b, depth + 1)?);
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
            let part = |p: &mut Plan, k: usize| {
                sub(p, &|n| match *n {
                    Node::Select { elem: e, mask, t, f } if e == elem => Some([mask, t, f][k]),
                    _ => None,
                })
            };
            let (m, t, f) = (part(p, 0)?, part(p, 1)?, part(p, 2)?);
            p.graph.select(elem, m, t, f)
        }
        Node::Cmp { elem, op, .. } => {
            let part = |p: &mut Plan, k: usize| {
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
    let mut all = match p.graph.at(n) {
        Node::Iv { .. } | Node::Acc { .. } | Node::Raw { .. } | Node::Cycle { .. } => false,
        Node::Load { acc, .. } => p.accesses[acc as usize].stride == Stride::Same,
        _ => true,
    };
    if all {
        Graph::operands(p.graph.at(n), |o| all &= fixed(p, o));
    }
    all
}
