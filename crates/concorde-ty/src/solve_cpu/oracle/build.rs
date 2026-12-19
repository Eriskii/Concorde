//! Interning of parsed oracle types into the CPU interner, bottom-up.

use super::ast::{Ast, Node};
use crate::consts::{CONST_TAG, ck, tk, ty};
use crate::solve_cpu::Tcx;
use std::collections::HashMap;

const UNVISITED: u32 = u32::MAX - 1;

impl Ast {
    /// Whether node `i` or anything below it is unsupported.
    pub fn bad(&self, i: usize, memo: &mut HashMap<usize, Option<&'static str>>) -> Option<&'static str> {
        if let Some(&r) = memo.get(&i) {
            return r;
        }
        let r = match &self.nodes[i] {
            Node::Unsupported(w) => Some(*w),
            Node::One(_, c) => self.bad(*c, memo),
            Node::Array(a, b) => self.bad(*a, memo).or_else(|| self.bad(*b, memo)),
            Node::Tuple(v) | Node::Adt(_, v) | Node::FnDef(_, v) | Node::Proj(_, v) => {
                v.iter().find_map(|&c| self.bad(c, memo))
            }
            Node::Closure(_, _, p, s, u) => p.iter().chain([s, u]).find_map(|&c| self.bad(c, memo)),
            Node::FnPtr(_, ins, out) => ins.iter().chain([out]).find_map(|&c| self.bad(c, memo)),
            Node::Dyn { args, binds, .. } => {
                args.iter().copied().chain(binds.iter().map(|b| b.1)).find_map(|c| self.bad(c, memo))
            }
            _ => None,
        };
        memo.insert(i, r);
        r
    }

    /// Interns the given nodes (and everything below them), bottom-up. `ids[i]` is the type id (or tagged const) of
    /// `roots[i]`; nodes with unsupported parts get `u32::MAX`.
    pub fn build(&self, m: &mut Tcx, roots: &[usize]) -> Result<Vec<u32>, String> {
        let mut memo = HashMap::new();
        let mut ids = vec![UNVISITED; self.nodes.len()];
        Ok(roots
            .iter()
            .map(|&r| if self.bad(r, &mut memo).is_some() { u32::MAX } else { self.intern(m, r, &mut ids) })
            .collect())
    }

    fn intern(&self, m: &mut Tcx, i: usize, ids: &mut [u32]) -> u32 {
        if ids[i] != UNVISITED {
            return ids[i];
        }
        let id = match &self.nodes[i] {
            Node::Leaf(t) => *t,
            Node::Const(val, is_bool) => {
                let t = if *is_bool { ty::BOOL } else { ty::UINT0 + 5 };
                m.intern_list(&[ck::VALUE, t, *val as u32, (*val >> 32) as u32]) | CONST_TAG
            }
            Node::Unsupported(_) => u32::MAX,
            Node::One(kind, c) => {
                let c = self.intern(m, *c, ids);
                m.mk(*kind, c, 0)
            }
            Node::Array(a, c) => {
                let (a, cc) = (self.intern(m, *a, ids), self.intern(m, *c, ids));
                m.mk(tk::ARRAY, a, if cc & CONST_TAG != 0 { cc & !CONST_TAG } else { 0 })
            }
            Node::Tuple(v) if v.is_empty() => ty::UNIT,
            Node::Tuple(v) => {
                let l = self.intern_vec(m, v, ids);
                m.mk(tk::TUPLE, l, 0)
            }
            Node::Adt(d, v) | Node::FnDef(d, v) | Node::Proj(d, v) => {
                let kind = match self.nodes[i] {
                    Node::Adt(..) => tk::ADT,
                    Node::FnDef(..) => tk::FN_DEF,
                    _ => tk::ALIAS_PROJ,
                };
                let l = self.intern_vec(m, v, ids);
                m.mk(kind, *d, l)
            }
            Node::Foreign(d) => m.mk(tk::FOREIGN, *d, 0),
            Node::Closure(d, kind, parent, sig, upv) => {
                let mut l: Vec<u32> = parent.iter().map(|&c| self.intern(m, c, ids)).collect();
                l.extend([ty::INT0 + kind, self.intern(m, *sig, ids), self.intern(m, *upv, ids)]);
                let lid = m.intern_list(&l);
                m.mk(tk::CLOSURE, *d, lid)
            }
            Node::FnPtr(h, ins, out) => {
                let mut l = vec![*h];
                l.extend(ins.iter().map(|&c| self.intern(m, c, ids)));
                l.push(self.intern(m, *out, ids));
                let lid = m.intern_list(&l);
                m.mk(tk::FN_PTR, lid, 0)
            }
            Node::Dyn { principal, autos, args, binds } => {
                let mut l = vec![*principal, autos.len() as u32];
                l.extend(autos.iter().copied());
                l.push(args.len() as u32);
                l.extend(args.iter().map(|&c| self.intern(m, c, ids)));
                l.push(binds.len() as u32);
                for &(it, t) in binds {
                    l.extend([it, self.intern(m, t, ids)]);
                }
                let lid = m.intern_list(&l);
                m.mk(tk::DYN, lid, 0)
            }
        };
        ids[i] = id;
        id
    }

    fn intern_vec(&self, m: &mut Tcx, v: &[usize], ids: &mut [u32]) -> u32 {
        let l: Vec<u32> = v.iter().map(|&c| self.intern(m, c, ids)).collect();
        m.intern_list(&l)
    }
}
