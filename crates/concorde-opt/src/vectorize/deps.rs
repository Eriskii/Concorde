//! Dependences between the memory accesses of a loop: how many iterations may run at once, and what has to be checked
//! before the loop when the addresses are not known to be apart.
//!
//! The vector loop does each access for all its lanes before it does the next one in program order. That changes the
//! order of two accesses `P` (first in the program) and `Q` only where `Q` of an earlier iteration and `P` of a later
//! one, `d` iterations on with `0 < d < lanes`, touch a common byte. With both moving by `s` per iteration and `D = start
//! of Q - start of P`, that is `D - size of P < d * s < D + size of Q`.

use super::expr::Node;
use super::legal::{Access, Check, Group, MAX_LANES, Plan, Stride};
use crate::scev::Lin;

const MAX_CHECKS: usize = 8;

pub fn check(p: &mut Plan) -> Result<(), &'static str> {
    group(p);
    conditional(p)?;
    gaps(p)?;
    for j in 0..p.accesses.len() {
        for i in 0..j {
            let (a, b) = (&p.accesses[i], &p.accesses[j]);
            if !(a.used && b.used && (a.store || b.store)) {
                continue;
            }
            let c = match pair(a, b, p.max_lanes)? {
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
            p.graph.at(b.mask) == Node::True
                && !(a.store && b.store)
                && (b.group, b.off, b.elem.bits()) == (a.group, a.off, a.elem.bits())
        };
        if !p.accesses.iter().any(covers) {
            return Err(if a.store { "a conditional store" } else { "a conditional load" });
        }
    }
    Ok(())
}

/// Loads of every n-th element also read what lies between, up to the next element the loop is known to load.
fn gaps(p: &mut Plan) -> Result<(), &'static str> {
    for a in p.accesses.iter().filter(|a| a.used) {
        if let Stride::Every(n) = a.stride {
            let size = a.elem.bits() as i64 / 8;
            // The bytes up to `n` elements on belong to this iteration's own loads, or to the next complete iteration's,
            // which there must be then.
            let end = a.off + (n as i64 - 1) * size;
            let whole = p.accesses.iter().any(|b| {
                b.group == a.group && b.off >= end && p.graph.at(b.mask) == Node::True && b.elem.bits() == a.elem.bits()
            });
            if !whole {
                p.direct = None;
                p.live_outs.clear();
                p.keep = 1;
            }
        }
    }
    Ok(())
}

enum Pair {
    /// This many lanes are safe.
    Lanes(u32),
    Check(Check),
    /// Steps differ: the whole ranges must be apart.
    Ranges,
}

fn size(a: &Access) -> i64 {
    a.elem.bits() as i64 / 8
}

/// Bytes an access reads per element, gaps included.
fn reach(a: &Access) -> i64 {
    match a.stride {
        Stride::Every(n) => size(a) * n as i64,
        _ => size(a),
    }
}

fn pair(p: &Access, q: &Access, lanes: u32) -> Result<Pair, &'static str> {
    if p.step != q.step {
        return Ok(Pair::Ranges);
    }
    let s = p.step;
    let dist: Lin = q.start.sub(&p.start).ok_or("addresses with too many parts")?;
    let (sp, sq) = (reach(p), reach(q));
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
    Ok(Pair::Check(Check::Distance { dist, step: s, first: sp, second: sq }))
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
        let hi = same().map(|x| x.off + reach(x)).max().unwrap_or(a.off + reach(a));
        (a.group, lo, hi)
    };
    let (x, y) = (whole(a), whole(b));
    if x.0 <= y.0 { Check::Apart { a: x, b: y } } else { Check::Apart { a: y, b: x } }
}
