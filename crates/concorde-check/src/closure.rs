//! Closures: a closure type `CLOSURE(def, [parent args.., kind, sig, upvars])` with variables for the parameters and
//! the return type. The signature is not deduced here: it is the pending `Fn*` obligations and projections on the
//! closure's type that bind the variables, once the closure has been unified with the type parameter they mention
//! (this is rustc's "deduce from pending obligations", done by the rounds themselves).
//! Not done: capture analysis, so the kind is always `Fn` and the upvar tuple is `()`.

use crate::ast::{NONE, k};
use crate::cx::Chk;
use concorde_resolve::consts::dk;
use concorde_ty::consts::{tk, ty};

/// Stand-in defs of closures are unique over the process (solver caches are keyed by them).
static NEXT_CLOSURE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

impl Chk<'_> {
    /// `PARAM` types for all generics of `def` (parents first), the arguments a closure inherits.
    pub fn identity_args(&mut self, def: u32) -> Vec<u32> {
        let mut chain = vec![];
        let mut d = def;
        while d != NONE && chain.len() < 4 {
            chain.push(d);
            d = self.w.parent(d);
        }
        let mut out = vec![];
        for &d in chain.iter().rev() {
            if self.w.kind(d) == dk::TRAIT {
                out.push(ty::SELF_PARAM);
            }
            for &p in self.f.param_defs.get(&d).cloned().unwrap_or_default().iter() {
                if self.f.const_params.get(&d).is_some_and(|v| v.contains(&self.f.param_index[&p])) {
                    out.push(self.error_const());
                } else {
                    out.push(self.mk(tk::PARAM, self.f.param_index[&p], self.w.defs[p as usize].name));
                }
            }
        }
        out
    }

    pub fn gen_closure(&mut self, bi: usize, n: u32) {
        let b = self.bodies[bi];
        let g = self.g(bi, n);
        let t = self.ty[g as usize];
        if b.fl(n) & (k::F_ASYNC | k::F_CONST | k::F_CL_STATIC) != 0 {
            return self.unsupported(bi, "async/const/static closure");
        }
        let kids = b.kids(n);
        let body = *kids.last().unwrap();
        let mut ins = vec![];
        for &c in &kids {
            if b.kind[c as usize] != k::PARAM {
                continue;
            }
            let ck_ = b.kids(c);
            let pat = ck_[0];
            let pt = match (b.fl(c) & k::F_HAS_TY != 0, ck_.get(1)) {
                (true, Some(&tn)) => self.lower_ty(bi, tn),
                _ => self.fresh(),
            };
            let gp = self.g(bi, pat);
            self.unify(self.pexp[gp as usize], pt);
            self.bm[gp as usize] = 0;
            let gc = self.g(bi, c);
            self.unify(self.ty[gc as usize], pt);
            ins.push(pt);
        }
        let ret = if b.fl(n) & k::F_CL_RET != 0 {
            let rt = kids
                .iter()
                .rev()
                .nth(1)
                .copied()
                .filter(|&x| (k::TY_PATH..=k::TY_TYPEOF).contains(&b.kind[x as usize]));
            match rt {
                Some(x) => self.lower_ty(bi, x),
                None => self.fresh(),
            }
        } else {
            self.fresh()
        };
        self.closure_ret.insert(g, ret);
        let bt = self.ty[self.g(bi, body) as usize];
        self.coerce_site(bi, self.g(bi, body), bt, ret);
        // The closure type.
        let owner = self.bi[bi].def;
        // Numbering is per enclosing closure (or the fn itself), like rustc's def paths.
        let mut enclosing = NONE;
        let mut anc = b.parent[n as usize];
        while anc != NONE {
            if b.kind[anc as usize] == k::E_CLOSURE {
                enclosing = self.g(bi, anc);
                break;
            }
            anc = b.parent[anc as usize];
        }
        let slot = if enclosing == NONE { u32::MAX - bi as u32 } else { enclosing };
        let idx = {
            let e = self.closure_count.entry(slot).or_insert(0);
            *e += 1;
            *e - 1
        };
        let prefix = match self.closure_path.get(&enclosing) {
            Some(p) if enclosing != NONE => p.clone(),
            _ => self.f.paths[owner as usize].clone(),
        };
        let def = self.w.defs.len() as u32 + NEXT_CLOSURE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = format!("{prefix}::{{closure#{idx}}}");
        self.closure_path.insert(g, path.clone());
        self.closures.push((def, path));
        let mut args = self.identity_args(owner);
        let mut l = vec![0u32];
        l.extend(ins);
        l.push(ret);
        let lid = self.s.tcx.intern_list(&l);
        let sig = self.mk(tk::FN_PTR, lid, 0);
        let unit = ty::UNIT;
        args.extend([ty::INT0, sig, unit]);
        let al = self.s.tcx.intern_list(&args);
        let ct = self.mk(tk::CLOSURE, def, al);
        self.unify(t, ct);
    }

    pub fn closure_ret_var(&mut self, bi: usize, p: u32) -> u32 {
        let g = self.g(bi, p);
        match self.closure_ret.get(&g) {
            Some(&r) => r,
            None => {
                self.unsupported(bi, "closure");
                ty::ERROR
            }
        }
    }

    /// `closure as fn(..)`: the closure's signature is the pointer's.
    pub fn closure_to_fn_ptr(&mut self, _i: usize, from: u32, to: u32) {
        let a = self.list(self.ent(from)[2]);
        let sig = a[a.len() - 2];
        let (ls, lt) = (self.list(self.ent(sig)[1]), self.list(self.ent(to)[1]));
        if ls.len() == lt.len() {
            for (x, y) in ls[1..].iter().zip(lt[1..].iter()) {
                self.unify(*x, *y);
            }
        }
    }
}
