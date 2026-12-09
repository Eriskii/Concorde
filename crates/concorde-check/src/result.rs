//! Final per-node results of a wave, printed in the oracle's type syntax.

use crate::cx::{Adj, Chk};
use concorde_ty::print::{Names, Printer};

/// `Facts` plus the closures this wave made up.
struct ChkNames<'a> {
    f: &'a crate::facts::Facts,
    closures: &'a [(u32, String)],
}

impl Names for ChkNames<'_> {
    fn sym(&self, s: u32) -> String {
        self.f.sym(s)
    }
    fn def_path(&self, d: u32) -> String {
        match self.closures.iter().find(|c| c.0 == d) {
            Some(c) => c.1.clone(),
            None => self.f.def_path(d),
        }
    }
    fn def_name(&self, d: u32) -> String {
        self.f.def_name(d)
    }
    fn parent_def(&self, d: u32) -> u32 {
        self.f.parent_def(d)
    }
    fn generics_count(&self, d: u32) -> usize {
        self.f.generics_count(d)
    }
}

#[derive(Clone, Debug, Default)]
pub struct BodyResult {
    pub unsupported: Option<String>,
    /// `(local node, resolved type text)` for every node that has a type.
    pub tys: Vec<(u32, String)>,
    pub callees: Vec<(u32, String, Vec<String>)>,
    pub adjs: Vec<(u32, Vec<Adj>)>,
    pub peeled: Vec<(u32, u32)>,
}

/// The printer indexes const lists that the header lowering left empty (error consts): print `{unprintable}` then.
fn safe(f: impl FnOnce() -> String) -> String {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|_| "{unprintable}".to_string())
}

impl Chk<'_> {
    pub fn results(&mut self) -> Vec<BodyResult> {
        let n = self.n_nodes;
        let resolved: Vec<u32> = (0..n)
            .map(|g| if self.ty[g] == concorde_ty::consts::UNSET { 0 } else { self.resolve(self.ty[g]) })
            .collect();
        let callee_res: Vec<(u32, u32, Vec<u32>)> = {
            let mut v: Vec<(u32, u32, Vec<u32>)> =
                self.callee.iter().map(|(&g, c)| (g, c.def, c.args.clone())).collect();
            v.sort_by_key(|x| x.0);
            v.into_iter().map(|(g, d, a)| (g, d, a.into_iter().map(|t| self.resolve(t)).collect())).collect()
        };
        let names = ChkNames { f: self.f, closures: &self.closures };
        let pr = Printer::new(self.s.tcx.view(), &names);
        let mut out: Vec<BodyResult> = (0..self.bodies.len()).map(|_| BodyResult::default()).collect();
        for bi in 0..self.bodies.len() {
            let base = self.bi[bi].base as usize;
            let len = self.bi[bi].len as usize;
            out[bi].unsupported = self.bi[bi].unsupported.clone();
            for l in 0..len {
                let t = resolved[base + l];
                if t != 0 {
                    out[bi].tys.push((l as u32, safe(|| pr.ty(t))));
                }
            }
        }
        for (g, d, args) in callee_res {
            let bi = self.body_of(g);
            let l = g - self.bi[bi].base;
            out[bi].callees.push((
                l,
                self.f.paths.get(d as usize).cloned().unwrap_or_default(),
                args.iter()
                    .map(|&a| {
                        safe(|| {
                            let mut s = String::new();
                            pr.arg(a, &mut s);
                            s
                        })
                    })
                    .collect(),
            ));
        }
        let mut adjs: Vec<(&u32, &Vec<Adj>)> = self.adj.iter().collect();
        adjs.sort_by_key(|x| *x.0);
        for (&g, a) in adjs {
            let bi = self.body_of(g);
            out[bi].adjs.push((g - self.bi[bi].base, a.clone()));
        }
        let mut pe: Vec<(&u32, &u32)> = self.padj.iter().collect();
        pe.sort_by_key(|x| *x.0);
        for (&g, &c) in pe {
            let bi = self.body_of(g);
            out[bi].peeled.push((g - self.bi[bi].base, c));
        }
        out
    }
}
