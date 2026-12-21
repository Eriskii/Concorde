//! Const values shared by the lowering shards (`shared.rs`): a const or static evaluated by one shard is not evaluated
//! again by the others. A value (`CVal`) is a function of the const and the world: whichever shard evaluates it gets the
//! same bytes and targets. It is shared when its key and every function it points at name only types of the shards'
//! common interner prefix (the same ids in every shard); a shard reads it into `Rc`s of its own (`CVal`), once, and
//! keeps that copy (`Cx::const_vals`). Failed evaluations are shared the same way (they are not tried again).

use crate::canon::Prefix;
use crate::ceval::{CTarget, CVal};
use crate::cx::Cx;
use crate::inst::Key;
use concorde_ty::consts::CONST_TAG;
use std::rc::Rc;
use std::sync::Arc;

/// A `CVal` other threads can read.
pub struct SVal {
    bytes: Vec<u8>,
    align: u32,
    ptrs: Vec<(u32, STarget, u32)>,
}

enum STarget {
    Func(Key),
    Ro(Arc<Vec<u8>>),
    Static(u32),
    Mem(Arc<SVal>),
    Own(Arc<SVal>),
}

/// What the build's table holds for a const: its value, or why its evaluation failed.
#[derive(Clone)]
pub enum Shared {
    Val(Arc<SVal>),
    Failed(Arc<str>),
}

/// Whether the generic arguments `args` are all of the prefix `p`.
pub(crate) fn old_args(p: Prefix, args: &[u32]) -> bool {
    args.iter().all(|&a| if a & CONST_TAG != 0 { (a & !CONST_TAG) < p.pool } else { a < p.types })
}

/// Whether `k` names only what the prefix `p` holds (a drop glue's type, the arguments).
fn old_key(p: Prefix, k: &Key) -> bool {
    (k.kind != crate::inst::kind::DROP || k.def < p.types) && old_args(p, &k.args)
}

pub(crate) fn to_shared(p: Prefix, v: &CVal) -> Option<SVal> {
    let mut ptrs = Vec::with_capacity(v.ptrs.len());
    for (at, t, off) in &v.ptrs {
        let t = match t {
            CTarget::Func(k) if old_key(p, k) => STarget::Func(k.clone()),
            CTarget::Func(_) => return None,
            CTarget::Ro(b) => STarget::Ro(Arc::new(b.to_vec())),
            CTarget::Static(d) => STarget::Static(*d),
            CTarget::Mem(c) => STarget::Mem(Arc::new(to_shared(p, c)?)),
            CTarget::Own(c) => STarget::Own(Arc::new(to_shared(p, c)?)),
        };
        ptrs.push((*at, t, *off));
    }
    Some(SVal { bytes: v.bytes.clone(), align: v.align, ptrs })
}

pub(crate) fn from_shared(v: &SVal) -> CVal {
    let ptrs = v
        .ptrs
        .iter()
        .map(|(at, t, off)| {
            let t = match t {
                STarget::Func(k) => CTarget::Func(k.clone()),
                STarget::Ro(b) => CTarget::Ro(Rc::new(b.to_vec())),
                STarget::Static(d) => CTarget::Static(*d),
                STarget::Mem(c) => CTarget::Mem(Rc::new(from_shared(c))),
                STarget::Own(c) => CTarget::Own(Rc::new(from_shared(c))),
            };
            (*at, t, *off)
        })
        .collect();
    CVal { bytes: v.bytes.clone(), align: v.align, ptrs }
}

impl Cx<'_> {
    /// The table's key of const `key` (`[kind, def, args..]`), when this context shares the build's tables and the key
    /// names only the prefix.
    fn const_share_key(&self, key: &Key) -> Option<(Prefix, Vec<u32>)> {
        let p = self.shares()?;
        if !old_key(p, key) {
            return None;
        }
        let mut k = Vec::with_capacity(key.args.len() + 2);
        k.push(key.kind as u32 | (key.inh as u32) << 8);
        k.push(key.def);
        k.extend_from_slice(&key.args);
        Some((p, k))
    }

    /// The value (or the failure) another shard found for const `key`.
    pub(crate) fn shared_const(&self, key: &Key) -> Option<Result<Rc<CVal>, String>> {
        let (_, k) = self.const_share_key(key)?;
        Some(match self.sh.consts.get(&k)? {
            Shared::Val(v) => Ok(Rc::new(from_shared(&v))),
            Shared::Failed(e) => Err(e.to_string()),
        })
    }

    /// Offers the value (or the failure) of const `key` to the other shards.
    pub(crate) fn share_const(&self, key: &Key, r: Result<&CVal, &str>) {
        let Some((p, k)) = self.const_share_key(key) else { return };
        let s = match r {
            Ok(v) => match to_shared(p, v) {
                Some(v) => Shared::Val(Arc::new(v)),
                None => return,
            },
            Err(e) => Shared::Failed(e.into()),
        };
        self.sh.consts.put(&k, s);
    }
}

impl Cx<'_> {
    /// The value of a non-generic const or static whose initializer is a lone integer, `bool`, `char` or byte literal of
    /// its own integer, `bool` or `char` type, without lowering and running it (about a fifth of std's evaluations):
    /// the literal's bits as the lowerer's `Const` would hold them, cut to the type's size. `None` for anything else.
    pub(crate) fn literal_const(&mut self, key: &Key, t: u32) -> Option<CVal> {
        use concorde_check::ast::{k, lit};
        use concorde_codegen::opcodes::*;
        use concorde_resolve::consts::dk;
        use concorde_ty::consts::tk;
        if key.kind != crate::inst::kind::ITEM
            || !key.args.is_empty()
            || !matches!(self.w.kind(key.def), dk::CONST | dk::ASSOC_CONST | dk::STATIC | dk::FIELD)
            || !matches!(self.tkind(t), tk::INT | tk::UINT | tk::BOOL | tk::CHAR)
        {
            return None;
        }
        let tb = self.body_or_check(key.def)?;
        if tb.unsupported.is_some() {
            return None;
        }
        let b = &tb.body;
        let block = b.kid_list(0).iter().rev().copied().find(|&c| b.kind[c as usize] == k::E_BLOCK)?;
        let [stmt] = b.kid_list(block)[..] else { return None };
        let [n] = b.kid_list(stmt)[..] else { return None };
        if b.kind[stmt as usize] != k::STMT_EXPR
            || b.kind[n as usize] != k::E_LIT
            || b.flags[block as usize] != 0
            || [block, stmt, n].iter().any(|x| tb.adj.contains_key(x))
            || !matches!(b.lit[n as usize], lit::INT | lit::CHAR | lit::BYTE | lit::BOOL)
            || self.mono(tb.ty[n as usize], &[]).ok()? != t
        {
            return None;
        }
        let tl = self.tl(t).ok()?;
        if !matches!(tl.sc?, TY_I8 | TY_I16 | TY_I32 | TY_I64) || self.tkind(t) == concorde_ty::consts::tk::FLOAT {
            return None;
        }
        let bytes = b.litval[n as usize].to_le_bytes()[..tl.size as usize].to_vec();
        Some(CVal { bytes, align: tl.align, ptrs: vec![] })
    }
}
