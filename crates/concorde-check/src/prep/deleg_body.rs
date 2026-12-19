//! The body of a delegated fn (`deleg.rs`), as rustc's HIR has it:
//!
//! ```text
//! { target statements (self = arg0); [target statements (self = argI), for each mapped I;] tail }
//! tail = callee(target tail (self = arg0), .., target tail (self = argI), .., argJ, ..)
//!      | From::from(Self(callee(..)))   (an output that mentions `Self`, `Deleg::wrap`)
//! ```
//!
//! The target is emitted once per argument it maps (the first, and in a trait impl each `Self`-typed one,
//! `Deleg::mapped`). The front's body records name expander nodes, so only the first copy takes them
//! (`records::apply`); the others get the first's resolutions node by node (`finish`), their own `self`.

use super::deleg::Deleg;
use super::flatten::Flattener;
use crate::ast::{Body, NONE, k};
use crate::facts::Facts;
use concorde_expand::driver::Expander;
use concorde_resolve::consts::res;

/// Body-only flags (above the AST's 16): the call a delegated fn makes, and its callee path.
pub const F_DELEG_CALL: u32 = 1 << 16;
pub const F_DELEG_CALLEE: u32 = 1 << 17;

/// A delegated fn's flat body, and per copy of its target (in the order the target maps the arguments): the flat
/// nodes it emitted, in order, and the parameter pattern `self` is.
pub struct DelegBody {
    pub body: Body,
    pub copies: Vec<(Vec<u32>, u32)>,
}

/// The field `self.f` of the target's tail (`self.0.a`, `*self.0`): `(is a tuple field, its index or name)`.
fn self_field(ex: &Expander, tail: usize) -> Option<(bool, u32)> {
    let a = &ex.arena;
    let mut n = tail;
    let mut last = None;
    for _ in 0..64 {
        let kids: Vec<usize> = a.children(n).filter(|&c| a.kind(c) != k::ATTR).collect();
        match a.kind(n) {
            k::E_PAREN | k::E_UNARY => n = *kids.first()?,
            k::E_FIELD => {
                last = Some((false, a.payload[n]));
                n = *kids.first()?;
            }
            k::E_TUPLE_FIELD => {
                // The index from the token (`x.0.1` lexes `0.1` as one float, split by `F_TF_SECOND`), as flatten
                // reads it.
                let tok = a.payload[n] as usize;
                let t = &ex.toks;
                let txt = String::from_utf8_lossy(ex.src.text(t.lo[tok], t.hi[tok])).to_string();
                let part = match txt.split_once('.') {
                    Some((x, y)) => if k::flags_of(a.head[n]) & k::F_TF_SECOND != 0 { y } else { x }.to_string(),
                    None => txt,
                };
                last = Some((true, part.trim_end_matches(|c: char| !c.is_ascii_digit()).parse().unwrap_or(u32::MAX)));
                n = *kids.first()?;
            }
            k::E_PATH => return last,
            _ => return None,
        }
    }
    None
}

/// The flat body of delegated fn `d` (`x`).
pub fn deleg_body(ex: &Expander, merged_old: &[u32], f: &Facts, d: u32, x: &Deleg) -> Result<DelegBody, String> {
    let a = &ex.arena;
    let old = |n: u32| merged_old.get(n as usize).copied().ok_or("fn delegation: node outside the arena");
    let (reuse_old, item_old) = (old(x.reuse)?, old(x.node)?);
    let mut fl = Flattener { ex, b: Body { def: d, ..Default::default() }, inline_consts: false, lazy: None };
    let sp = fl.span_of(item_old as usize);
    fl.b.push(k::FN, 0, a.payload[item_old as usize], NONE, sp);
    let ps = fl.b.push(k::PARAMS, 0, NONE, 0, sp);
    let mut pats = vec![];
    for _ in 0..x.n_inputs {
        let p = fl.b.push(k::PARAM, 0, NONE, ps, sp);
        pats.push(fl.b.push(k::PAT_IDENT, 0, concorde_lex::sym::KW_SELF_LOWER, p, sp));
        fl.b.size[p as usize] = 2;
    }
    fl.b.size[ps as usize] = fl.b.len() as u32 - ps;
    let blk = fl.b.push(k::E_BLOCK, 0, NONE, 0, sp);
    // The target block's statements, its tail kept for the arguments it maps.
    let leaf = a.children(reuse_old as usize).find(|&c| a.kind(c) == k::FN_BODY).filter(|_| x.target);
    let root = leaf.and_then(|l| ex.body_root.get(&(l as u32)).copied());
    let (mut stmts, mut tail) = (vec![], None);
    if let Some(root) = root {
        let all: Vec<usize> = a.children(root as usize).filter(|&c| a.kind(c) != k::ATTR).collect();
        let n = all.len();
        for (i, &s) in all.iter().enumerate() {
            if i + 1 == n && a.kind(s) == k::STMT_EXPR {
                tail = a.children(s).find(|&c| a.kind(c) != k::ATTR);
            } else {
                stmts.push(s);
            }
        }
        // A tail that is a macro call expanded to statements (`self_0!(self)`): their last expression is the tail.
        for _ in 0..64 {
            let Some(t) = tail else { break };
            let Some(roots) = fl.exp_roots(t).filter(|r| a.kind(t) == crate::ast::k::E_MACRO && !r.is_empty()) else {
                break;
            };
            if !roots.iter().all(|&r| matches!(a.kind(r), k::STMT_LET | k::STMT_EXPR | k::STMT_SEMI | k::STMT_MACRO)) {
                break;
            }
            let last = *roots.last().unwrap();
            if a.kind(last) != k::STMT_EXPR {
                break;
            }
            stmts.extend(&roots[..roots.len() - 1]);
            tail = a.children(last).find(|&c| a.kind(c) != k::ATTR);
        }
    }
    // The arguments the target maps: the first, then the mapped ones.
    let maps: Vec<usize> =
        (0..pats.len()).filter(|&i| root.is_some() && (i == 0 || x.mapped.get(i) == Some(&true))).collect();
    let mut copies: Vec<(Vec<u32>, u32)> = maps.iter().map(|&i| (vec![], pats[i])).collect();
    for c in copies.iter_mut() {
        for &s in &stmts {
            let from = fl.b.len() as u32;
            fl.emit(s, blk);
            c.0.extend(from..fl.b.len() as u32);
        }
    }
    let st = fl.b.push(k::STMT_EXPR, 0, NONE, blk, sp);
    // `From::from(Self(call))` around the call when the output mentions `Self`.
    let mut wrap = None;
    if x.wrap {
        let t = tail.ok_or("fn delegation: an output with `Self` needs a target with a tail")?;
        let (tuple, field) =
            self_field(ex, t).ok_or("fn delegation: an output with `Self` needs a target `self.field`")?;
        let from = f.def("core::convert::From::from").ok_or("fn delegation: `From::from` not found")?;
        let outer = fl.b.push(k::E_CALL, 0, NONE, st, sp);
        let fp = fl.b.push(k::E_PATH, 0, NONE, outer, sp);
        fl.b.res[fp as usize] = res::make(res::DEF, from);
        fl.b.push(k::PATH_SEG, 0, f.names.get(from as usize).copied().unwrap_or(NONE), fp, sp);
        fl.b.size[fp as usize] = 2;
        let imp = x.ctx;
        let holder = if tuple && field == 0 {
            let c = fl.b.push(k::E_CALL, 0, NONE, outer, sp);
            let sp_ = fl.b.push(k::E_PATH, 0, NONE, c, sp);
            fl.b.res[sp_ as usize] = res::make(res::SELF_CTOR, imp);
            fl.b.push(k::PATH_SEG, 0, concorde_lex::sym::KW_SELF_UPPER, sp_, sp);
            fl.b.size[sp_ as usize] = 2;
            c
        } else if !tuple {
            let s = fl.b.push(k::E_STRUCT, 0, NONE, outer, sp);
            let sp_ = fl.b.push(k::E_PATH, 0, NONE, s, sp);
            fl.b.res[sp_ as usize] = res::make(res::SELF_TY_ALIAS, imp);
            fl.b.push(k::PATH_SEG, 0, concorde_lex::sym::KW_SELF_UPPER, sp_, sp);
            fl.b.size[sp_ as usize] = 2;
            fl.b.push(k::E_FIELD_INIT, 0, field, s, sp)
        } else {
            return Err("fn delegation: an output with `Self` maps through a tuple field other than `.0`".into());
        };
        wrap = Some([outer, holder]);
    }
    let call_parent = wrap.map_or(st, |w| w[1]);
    let call = fl.b.push(k::E_CALL, F_DELEG_CALL, NONE, call_parent, sp);
    let callee = fl.b.push(k::E_PATH, F_DELEG_CALLEE, NONE, call, sp);
    fl.b.res[callee as usize] = res::make(res::DEF, x.callee);
    fl.b.push(k::PATH_SEG, 0, f.names.get(x.callee as usize).copied().unwrap_or(NONE), callee, sp);
    fl.b.size[callee as usize] = 2;
    for (i, &p) in pats.iter().enumerate() {
        if let (Some(t), Some(ci)) = (tail, maps.iter().position(|&m| m == i)) {
            let from = fl.b.len() as u32;
            fl.emit(t, call);
            copies[ci].0.extend(from..fl.b.len() as u32);
            continue;
        }
        let e = fl.b.push(k::E_PATH, 0, NONE, call, sp);
        fl.b.res[e as usize] = res::make(res::LOCAL, p);
        fl.b.push(k::PATH_SEG, 0, concorde_lex::sym::KW_SELF_LOWER, e, sp);
        fl.b.size[e as usize] = 2;
    }
    let end = fl.b.len() as u32;
    fl.b.size[call as usize] = end - call;
    if let Some([outer, holder]) = wrap {
        fl.b.size[holder as usize] = end - holder;
        fl.b.size[outer as usize] = end - outer;
    }
    fl.b.size[st as usize] = end - st;
    fl.b.size[blk as usize] = end - blk;
    fl.b.size[0] = end;
    super::flatten::mark_async_closures(&mut fl.b);
    // Only the first copy is found by the records (`finish` gives the others its resolutions).
    for c in copies.iter().skip(1) {
        for &n in &c.0 {
            fl.b.old[n as usize] = NONE;
        }
    }
    Ok(DelegBody { body: fl.b, copies })
}

/// After the target's records are on the first copy: `self` in each copy is its parameter (the body resolver saw no
/// `self` parameter: it made `self` the module), and the other copies take the first's resolutions, a local of the
/// first's being the copy's own.
pub fn finish(db: &mut DelegBody) {
    let b = &mut db.body;
    let Some((first, _)) = db.copies.first() else { return };
    let first = first.clone();
    for (nodes, pat) in &db.copies {
        let pos = |n: u32| first.binary_search(&n).ok();
        for (j, &n) in nodes.iter().enumerate() {
            let o = first[j];
            let (mut r, rest, alias) = (b.res[o as usize], b.rest[o as usize], b.alias[o as usize]);
            if b.kind[o as usize] == k::E_PATH && is_self(b, o) {
                r = res::make(res::LOCAL, *pat);
            } else if res::class(r) == res::LOCAL
                && let Some(i) = pos(res::payload(r))
            {
                r = res::make(res::LOCAL, nodes[i]);
            }
            b.res[n as usize] = r;
            b.rest[n as usize] = if b.kind[o as usize] == k::E_PATH && is_self(b, o) { 0 } else { rest };
            b.alias[n as usize] = match pos(alias) {
                Some(i) if alias != NONE => nodes[i],
                _ => alias,
            };
        }
    }
}

/// Whether path node `n` is the one-segment `self`.
fn is_self(b: &Body, n: u32) -> bool {
    if b.fl(n) & (k::F_GLOBAL | k::F_QSELF) != 0 {
        return false;
    }
    let mut segs = b.children(n).filter(|&c| b.kind[c as usize] == k::PATH_SEG);
    matches!((segs.next(), segs.next()), (Some(s), None) if b.payload[s as usize] == concorde_lex::sym::KW_SELF_LOWER)
}
