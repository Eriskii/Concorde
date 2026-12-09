//! Interning of parsed oracle types into the CPU interner, bottom-up.

use super::ast::{Ast, Node};
use crate::consts::{CONST_TAG, tk, ty};
use crate::solve_cpu::Tcx;
use std::collections::HashMap;

impl Ast {
    pub fn is_unsupported(&self, i: usize) -> Option<&'static str> {
        self.nodes.get(i).and_then(|n| if let Node::Unsupported(w) = n { Some(*w) } else { None })
    }

    pub fn kids(&self, n: &Node) -> Vec<usize> {
        match n {
            Node::One(_, c) => vec![*c],
            Node::Array(a, b) => vec![*a, *b],
            Node::Tuple(v) | Node::Adt(_, v) | Node::FnDef(_, v) | Node::Proj(_, v) => v.clone(),
            Node::Closure(_, _, p, s, u) => p.iter().copied().chain([*s, *u]).collect(),
            Node::FnPtr(_, ins, out) => ins.iter().copied().chain([*out]).collect(),
            Node::Dyn { args, binds, .. } => args.iter().copied().chain(binds.iter().map(|b| b.1)).collect(),
            _ => vec![],
        }
    }

    /// Whether node `i` or anything below it is unsupported.
    pub fn bad(&self, i: usize, memo: &mut HashMap<usize, Option<&'static str>>) -> Option<&'static str> {
        if let Some(r) = memo.get(&i) {
            return *r;
        }
        let n = &self.nodes[i];
        let mut r = if let Node::Unsupported(w) = n { Some(*w) } else { None };
        if r.is_none() {
            for k in self.kids(n) {
                if let Some(w) = self.bad(k, memo) {
                    r = Some(w);
                    break;
                }
            }
        }
        memo.insert(i, r);
        r
    }

    /// Interns the given nodes (and everything below them), bottom-up in batches. `ids[i]` is the type id (or tagged
    /// const) of node `i`; nodes with unsupported parts keep `u32::MAX`.
    pub fn build(&self, m: &mut Tcx, roots: &[usize]) -> Result<Vec<u32>, String> {
        let n = self.nodes.len();
        let mut memo = HashMap::new();
        let mut height = vec![u32::MAX; n];
        // heights over supported nodes (children have smaller indices than parents, except through the dedup index)
        fn h(a: &Ast, i: usize, height: &mut Vec<u32>, memo: &mut HashMap<usize, Option<&'static str>>) -> u32 {
            if height[i] != u32::MAX {
                return height[i];
            }
            if a.bad(i, memo).is_some() {
                height[i] = 0;
                return 0;
            }
            let k = a.kids(&a.nodes[i]);
            let v = k.iter().map(|&c| h(a, c, height, memo) + 1).max().unwrap_or(0);
            height[i] = v;
            v
        }
        let mut need = vec![false; n];
        fn mark(a: &Ast, i: usize, need: &mut Vec<bool>) {
            if need[i] {
                return;
            }
            need[i] = true;
            for k in a.kids(&a.nodes[i]) {
                mark(a, k, need);
            }
        }
        for &r in roots {
            if self.bad(r, &mut memo).is_none() {
                mark(self, r, &mut need);
            }
        }
        let mut maxh = 0;
        for i in 0..n {
            if need[i] {
                maxh = maxh.max(h(self, i, &mut height, &mut memo));
            }
        }
        let mut ids = vec![u32::MAX; n];
        for level in 0..=maxh {
            let todo: Vec<usize> = (0..n).filter(|&i| need[i] && height[i] == level).collect();
            // lists first
            let mut lists: Vec<Vec<u32>> = Vec::new();
            for &i in &todo {
                if let Some(l) = self.list_of(i, &ids) {
                    lists.push(l);
                }
            }
            let lids: Vec<u32> = lists.iter().map(|l| m.intern_list(l)).collect();
            let mut li = 0;
            let mut reqs: Vec<[u32; 4]> = Vec::new();
            let mut slots: Vec<usize> = Vec::new();
            for &i in &todo {
                let own_list = self.list_of(i, &ids).map(|_| {
                    li += 1;
                    lids[li - 1]
                });
                match self.node_req(m, i, &ids, own_list)? {
                    Built::Id(v) => ids[i] = v,
                    Built::Req(r) => {
                        reqs.push(r);
                        slots.push(i);
                    }
                }
            }
            let res: Vec<u32> = reqs.iter().map(|r| m.mk(r[0], r[1], r[2])).collect();
            for (s, r) in slots.iter().zip(res) {
                ids[*s] = r;
            }
        }
        Ok(roots.iter().map(|&r| ids[r]).collect())
    }

    fn list_of(&self, i: usize, ids: &[u32]) -> Option<Vec<u32>> {
        let e = |v: &Vec<usize>| v.iter().map(|&c| ids[c]).collect::<Vec<u32>>();
        match &self.nodes[i] {
            Node::Tuple(v) if !v.is_empty() => Some(e(v)),
            Node::Adt(_, v) | Node::FnDef(_, v) | Node::Proj(_, v) => Some(e(v)),
            Node::Closure(_, kind, parent, sig, upv) => {
                let mut l = e(parent);
                l.extend([ty::INT0 + kind, ids[*sig], ids[*upv]]);
                Some(l)
            }
            Node::FnPtr(h, ins, out) => {
                let mut l = vec![*h];
                l.extend(ins.iter().map(|&c| ids[c]));
                l.push(ids[*out]);
                Some(l)
            }
            Node::Dyn { principal, autos, args, binds } => {
                let mut l = vec![*principal, autos.len() as u32];
                l.extend(autos.iter().copied());
                l.push(args.len() as u32);
                l.extend(args.iter().map(|&c| ids[c]));
                l.push(binds.len() as u32);
                for (it, t) in binds {
                    l.push(*it);
                    l.push(ids[*t]);
                }
                Some(l)
            }
            _ => None,
        }
    }

    fn node_req(&self, m: &mut Tcx, i: usize, ids: &[u32], list: Option<u32>) -> Result<Built, String> {
        let fl = |_: u32, _: &[u32]| 0u32;
        let elems = |v: &Vec<usize>| v.iter().map(|&c| ids[c]).collect::<Vec<u32>>();
        Ok(match &self.nodes[i] {
            Node::Leaf(t) => Built::Id(*t),
            Node::Const(val, is_bool) => {
                let t = if *is_bool { ty::BOOL } else { ty::UINT0 + 5 };
                let l = m.intern_list(&[crate::consts::ck::VALUE, t, *val as u32, (*val >> 32) as u32]);
                Built::Id(l | CONST_TAG)
            }
            Node::Unsupported(_) => Built::Id(u32::MAX),
            Node::One(kind, c) => Built::Req([*kind, ids[*c], 0, fl(*kind, &[ids[*c]])]),
            Node::Array(a, c) => {
                let cc = ids[*c];
                let b = if cc & CONST_TAG != 0 { cc & !CONST_TAG } else { 0 };
                Built::Req([tk::ARRAY, ids[*a], b, fl(tk::ARRAY, &[ids[*a]])])
            }
            Node::Tuple(vv) if vv.is_empty() => Built::Id(ty::UNIT),
            Node::Tuple(vv) => Built::Req([tk::TUPLE, list.unwrap(), 0, fl(tk::TUPLE, &elems(vv))]),
            Node::FnPtr(_, ins, out) => {
                let mut e = elems(ins);
                e.push(ids[*out]);
                Built::Req([tk::FN_PTR, list.unwrap(), 0, fl(tk::FN_PTR, &e)])
            }
            Node::Closure(d, ..) => Built::Req([tk::CLOSURE, *d, list.unwrap(), 0]),
            Node::Adt(d, vv) => Built::Req([tk::ADT, *d, list.unwrap(), fl(tk::ADT, &elems(vv))]),
            Node::Foreign(d) => Built::Req([tk::FOREIGN, *d, 0, 0]),
            Node::FnDef(d, vv) => Built::Req([tk::FN_DEF, *d, list.unwrap(), fl(tk::FN_DEF, &elems(vv))]),
            Node::Proj(it, vv) => Built::Req([tk::ALIAS_PROJ, *it, list.unwrap(), fl(tk::ALIAS_PROJ, &elems(vv))]),
            Node::Dyn { args, binds, .. } => {
                let mut e = elems(args);
                e.extend(binds.iter().map(|b| ids[b.1]));
                Built::Req([tk::DYN, list.unwrap(), 0, fl(tk::DYN, &e)])
            }
        })
    }
}

enum Built {
    Id(u32),
    Req([u32; 4]),
}
