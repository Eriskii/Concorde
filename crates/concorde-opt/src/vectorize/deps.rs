//! Dependences between the memory accesses of a loop: how many iterations may run at once, and what has to be checked
//! before the loop when the addresses are not known to be apart.
//!
//! The vector loop does each access for all its lanes before it does the next one in program order. That changes the
//! order of two accesses `P` (first in the program) and `Q` only where `Q` of an earlier iteration and `P` of a later
//! one, `d` iterations on with `0 < d < lanes`, touch a common byte. With both moving by `s` per iteration and `D = start
//! of Q - start of P`, that is `D - size of P < d * s < D + size of Q`.

use super::expr::Node;
use super::legal::{Access, Check, Group, MAX_LANES, Plan};
use crate::scev::Lin;

const MAX_CHECKS: usize = 8;
/// Accesses of a group this close together (a struct's fields, an element's neighbours) are checked as one.
const NEAR: i64 = 64;

pub fn check(p: &mut Plan) -> Result<(), &'static str> {
    group(p);
    conditional(p)?;
    super::bundle::find(p)?;
    gaps(p);
    for j in 0..p.accesses.len() {
        for i in 0..j {
            let (a, b) = (&p.accesses[i], &p.accesses[j]);
            if !(a.used && b.used && (a.store || b.store)) {
                continue;
            }
            let c = match pair(p, a, b)? {
                Pair::Lanes(n) => {
                    p.max_lanes = n;
                    continue;
                }
                Pair::Check(c) => c,
                Pair::Ranges => range(p, a, b),
            };
            if !p.checks.contains(&c) {
                p.checks.push(c);
            }
        }
    }
    if p.max_lanes < 2 {
        return Err("iterations depend on each other");
    }
    if p.checks.len() > MAX_CHECKS {
        return Err("too many overlap checks");
    }
    Ok(())
}

/// Puts accesses that stay a constant distance apart into one group.
fn group(p: &mut Plan) {
    for a in &mut p.accesses {
        let found = p.groups.iter().enumerate().find_map(|(i, g)| {
            let d = a.start.sub(&g.start)?.sconst()?;
            (g.step == a.step && d.unsigned_abs() < 1 << 20).then_some((i, d))
        });
        (a.group, a.off) = match found {
            Some((i, d)) => (i as u32, d),
            None => {
                p.groups.push(Group { start: a.start, step: a.step });
                (p.groups.len() as u32 - 1, 0)
            }
        };
    }
}

/// An access under a condition needs an unconditional one to the same place: see [`super::legal`].
fn conditional(p: &Plan) -> Result<(), &'static str> {
    for a in p.accesses.iter().filter(|a| a.used && p.graph.at(a.mask) != Node::True) {
        let covers = |b: &Access| {
            p.graph.at(b.mask) == Node::True && (b.group, b.off, b.elem.bits()) == (a.group, a.off, a.elem.bits())
        };
        if !p.accesses.iter().any(covers) {
            return Err(if a.store { "a conditional store" } else { "a conditional load" });
        }
    }
    Ok(())
}

/// Loads of every n-th element also read what lies between, up to the next element the loop is known to load.
fn gaps(p: &mut Plan) {
    for b in p.bundles.iter().filter(|b| !b.store) {
        // The bytes up to the last element belong to this iteration's own accesses, or to the next complete
        // iteration's, which there must be then.
        let last = b.off + (b.n as i64 - 1) * (b.elem.bits() as i64 / 8);
        let whole = p.accesses.iter().any(|a| {
            a.group == b.group && a.off >= last && p.graph.at(a.mask) == Node::True && a.elem.bits() == b.elem.bits()
        });
        if !whole {
            p.direct = None;
            p.live_outs.clear();
            p.keep = 1;
        }
    }
}

#[allow(clippy::large_enum_variant)] // (one at a time, on the stack)
enum Pair {
    /// This many lanes are safe.
    Lanes(u32),
    Check(Check),
    /// Steps differ: the whole ranges must be apart.
    Ranges,
}

pub fn size(a: &Access) -> i64 {
    a.elem.bits() as i64 / 8
}

/// Whether accesses of any two iterations of a round may change places: `Err` if some touch the same bytes, else what
/// has to be checked for it.
pub(super) fn unordered(p: &Plan, a: &Access, b: &Access) -> Result<Option<Check>, ()> {
    if a.step == b.step
        && let Some(d) = b.start.sub(&a.start).and_then(|d| d.sconst())
        && d.unsigned_abs() < 1 << 40
    {
        let lanes = p.max_lanes as i64;
        let clash = |k: i64| d - size(a) < k * a.step && k * a.step < d + size(b);
        return if (1 - lanes..lanes).any(clash) { Err(()) } else { Ok(None) };
    }
    Ok(Some(range(p, a, b)))
}

fn pair(plan: &Plan, p: &Access, q: &Access) -> Result<Pair, &'static str> {
    let lanes = plan.max_lanes;
    if p.step != q.step {
        return Ok(Pair::Ranges);
    }
    let s = p.step;
    let dist: Lin = q.start.sub(&p.start).ok_or("addresses with too many parts")?;
    let (sp, sq) = (size(p), size(q));
    if let Some(d) = dist.sconst() {
        // Far apart: no overlap whatever the lanes are. Also keeps the products small.
        if d.unsigned_abs() > 1 << 40 {
            return Ok(Pair::Lanes(lanes));
        }
        let clash = |k: i64| d - sp < k * s && k * s < d + sq;
        let first = (1..lanes as i64).find(|&k| clash(k)).unwrap_or(MAX_LANES as i64);
        // `k` iterations on is too far, so `k` lanes are fine; rounded down to a power of two.
        let safe = (first as u32).min(lanes);
        return Ok(Pair::Lanes(1 << safe.ilog2()));
    }
    // All bytes from the first to the last access around this one, and how far before it they begin.
    let hull = |a: &Access| {
        let near = |x: &&Access| (x.group, x.store) == (a.group, a.store) && x.used && (x.off - a.off).abs() <= NEAR;
        let near = || plan.accesses.iter().filter(near);
        let lo = near().map(|x| x.off).min().unwrap_or(a.off);
        let hi = near().map(|x| x.off + size(x)).max().unwrap_or(a.off + size(a));
        (a.off - lo, hi - lo)
    };
    let ((p0, first), (q0, second)) = (hull(p), hull(q));
    let dist = dist.add(&Lin::konst_of(64, (p0 - q0) as u64)).ok_or("addresses with too many parts")?;
    Ok(Pair::Check(Check::Distance { dist, step: s, first, second }))
}

/// The distances `D` for which some `d` in `1 .. lanes` clashes lie in this range (ends included).
pub fn clashing(lanes: u32, step: i64, first: i64, second: i64) -> (i64, i64) {
    let last = (lanes as i64 - 1) * step;
    (step.min(last) - second + 1, step.max(last) + first - 1)
}

/// The bytes of two accesses in all iterations, as (group, first offset, bytes per element).
fn range(p: &Plan, a: &Access, b: &Access) -> Check {
    // Accesses of one group share a check: take the group's whole extent.
    let whole = |a: &Access| {
        let same = || p.accesses.iter().filter(|x| x.used && x.group == a.group);
        let lo = same().map(|x| x.off).min().unwrap_or(a.off);
        let hi = same().map(|x| x.off + size(x)).max().unwrap_or(a.off + size(a));
        (a.group, lo, hi)
    };
    let (x, y) = (whole(a), whole(b));
    if x.0 <= y.0 { Check::Apart { a: x, b: y } } else { Check::Apart { a: y, b: x } }
}
