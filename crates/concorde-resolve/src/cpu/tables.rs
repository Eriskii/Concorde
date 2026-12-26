//! CPU version, part 2: the tables (defs, containers, entries, imports) and their construction.

use crate::consts::{NONE, NS_TYPE, PUBLIC, imp, res, seg};
use crate::input::ResolveInput;

#[derive(Clone, Copy, Debug)]
pub struct DefC {
    pub node: u32,
    pub kind: u32,
    pub attrs: u32,
    pub name: u32,
    pub parent: u32,
    pub module: u32,
    pub cidx: u32,
    pub krate: u32,
    pub vis: u32,
}

#[derive(Clone, Debug)]
pub struct Imp {
    pub flags: u32,
    pub module: u32,
    pub vis: u32,
    pub name: u32,
    pub segs: Vec<u32>,
    pub krate: u32,
    pub leaf: u32,
    pub ebase: u32,
    pub gp: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum St {
    Absent,
    Found,
    Indet,
    Weak,
}

#[derive(Clone, Copy, Debug)]
pub struct Look {
    pub st: St,
    pub res: u32,
    pub vis: u32,
    pub ambig: bool,
}

pub(super) const ABS: Look = Look { st: St::Absent, res: 0, vis: 0, ambig: false };
pub(super) const INDET: Look = Look { st: St::Indet, res: 0, vis: 0, ambig: false };

pub struct Tables {
    pub defs: Vec<DefC>,
    pub def_of: Vec<u32>,
    pub conts: Vec<u32>,
    pub cont_module: Vec<u32>,
    pub cont_kind: Vec<u32>,
    pub cont_crate: Vec<u32>,
    pub croot: Vec<u32>,
    pub croot_def: Vec<u32>,
    pub sym_bits: u32,
    pub n_syms: u32,
    pub n_crates: usize,
    pub pre_key: Vec<u64>,
    pub(super) pre_val: Vec<u32>,
    pub(super) pre_vis: Vec<u32>,
    pub ekey: Vec<u64>,
    pub eval: Vec<u32>,
    pub evis: Vec<u32>,
    pub epos: Vec<u32>,
    pub seg: Vec<(u32, u32)>,
    pub(super) ext: Vec<(u64, u32)>,
    pub dyn_ext: Vec<(u32, u32, u32)>,
    pub explicit_pre: Vec<bool>,
    pub imports: Vec<Imp>,
    pub glob0: Vec<(u32, u32, u32)>,
    pub gtarget: Vec<u32>,
    pub gseg: Vec<(u32, u32)>,
    pub istate: Vec<bool>,
    pub cprelude: Vec<u32>,
    pub unresolved: u32,
    pub duplicates: u32,
    pub wk: [u32; crate::consts::N_WK],
    pub editions: Vec<u32>,
    pub(super) no_core: Vec<bool>,
    pub(super) no_std: Vec<bool>,
    pub(super) inject: (u32, u32),
    pub(super) synth: Vec<(bool, [u32; 4])>,
}

impl Tables {
    pub fn new(input: &ResolveInput) -> Tables {
        let nc = input.crates.len();
        let ext_cap: usize = input.crates.iter().map(|c| c.extern_prelude.len()).sum();
        let mut ext = Vec::with_capacity(ext_cap);
        for (k, c) in input.crates.iter().enumerate() {
            for &(name, target) in &c.extern_prelude {
                ext.push(((k as u64) << 32 | name as u64, target));
            }
        }
        ext.sort_unstable();
        let w = input.wk;
        let synth = input
            .crates
            .iter()
            .map(|c| {
                let ed = ((c.edition.max(2015) - 2015) / 3).min(3) as usize;
                let sc = if c.no_std { w.core } else { w.std };
                let ok = !c.no_core && sc != NONE && w.prelude != NONE && w.rust_edition[ed] != NONE;
                (ok, [seg::ROOT, sc, w.prelude, w.rust_edition[ed]])
            })
            .collect();
        Tables {
            defs: Vec::new(),
            def_of: Vec::new(),
            conts: Vec::new(),
            cont_module: Vec::new(),
            cont_kind: Vec::new(),
            cont_crate: Vec::new(),
            croot: vec![NONE; nc],
            croot_def: vec![NONE; nc],
            sym_bits: crate::tables::bits(input.n_symbols + input.arena.head.len() / 60 + nc + 1),
            n_syms: input.n_symbols as u32,
            n_crates: nc,
            pre_key: Vec::new(),
            pre_val: Vec::new(),
            pre_vis: Vec::new(),
            ekey: Vec::new(),
            eval: Vec::new(),
            evis: Vec::new(),
            epos: Vec::new(),
            seg: Vec::new(),
            ext,
            dyn_ext: Vec::new(),
            explicit_pre: vec![false; nc],
            imports: Vec::new(),
            glob0: Vec::new(),
            gtarget: Vec::new(),
            gseg: Vec::new(),
            istate: Vec::new(),
            cprelude: vec![0; nc],
            unresolved: 0,
            duplicates: 0,
            wk: input.wk.syms,
            editions: input.crates.iter().map(|c| c.edition).collect(),
            no_core: input.crates.iter().map(|c| c.no_core).collect(),
            no_std: input.crates.iter().map(|c| c.no_std).collect(),
            inject: (w.core, w.std),
            synth,
        }
    }

    pub fn push_entry(&mut self, key: u64, val: u32, vis: u32) {
        self.pre_key.push(key);
        self.pre_val.push(val);
        self.pre_vis.push(vis);
    }

    pub fn ext_lookup(&self, krate: u32, name: u32) -> u32 {
        let key = (krate as u64) << 32 | name as u64;
        match self.ext.binary_search_by_key(&key, |e| e.0) {
            Ok(i) => self.ext[i].1,
            Err(_) => NONE,
        }
    }

    pub(super) fn ext_find(&self, krate: u32, name: u32) -> u32 {
        if !self.dyn_ext.is_empty()
            && let Some(e) = self.dyn_ext.iter().find(|e| e.0 == krate && e.1 == name)
        {
            return e.2;
        }
        self.ext_lookup(krate, name)
    }

    /// The root of the crate `name` names in `krate`'s extern prelude, as a lookup's answer.
    pub(super) fn ext_root(&self, krate: u32, name: u32) -> Option<Look> {
        let c2 = self.ext_find(krate, name);
        (c2 != NONE).then(|| Look {
            st: St::Found,
            res: res::def(self.croot_def[c2 as usize]),
            vis: PUBLIC,
            ambig: false,
        })
    }

    pub fn conts_krate(&self, c: u32) -> u32 {
        self.cont_crate[c as usize]
    }

    pub fn finish_containers(&mut self, input: &ResolveInput, def_of: &[u32]) {
        let nc = self.conts.len();
        self.cont_module.reserve(nc);
        self.cont_kind.reserve(nc);
        self.cont_crate.reserve(nc);
        for &d in &self.conts {
            let df = &self.defs[d as usize];
            self.cont_module.push(df.module);
            self.cont_kind.push(df.kind);
            self.cont_crate.push(df.krate);
        }
        for (k, c) in input.crates.iter().enumerate() {
            let d = def_of[c.root_node as usize];
            self.croot_def[k] = d;
            self.croot[k] = if d == NONE { NONE } else { self.defs[d as usize].cidx };
        }
    }

    pub(super) fn ancestor_or_self(&self, anc: u32, mut c: u32) -> bool {
        while c != NONE {
            if c == anc {
                return true;
            }
            c = self.cont_module[c as usize];
        }
        false
    }

    pub fn accessible(&self, vis: u32, from: u32) -> bool {
        vis == PUBLIC || self.ancestor_or_self(vis, from)
    }

    pub(super) fn vis_ge(&self, a: u32, b: u32) -> bool {
        a == PUBLIC || (b != PUBLIC && self.ancestor_or_self(a, b))
    }

    pub fn vis_min(&self, a: u32, b: u32) -> u32 {
        if self.vis_ge(a, b) { b } else { a }
    }

    /// Sorts the entries (plus the injected `extern crate` ones) by key, stably.
    pub fn sort_entries(&mut self) {
        let sb = self.sym_bits;
        for c in 0..self.n_crates {
            if self.no_core[c] {
                continue;
            }
            let name = if self.no_std[c] { self.inject.0 } else { self.inject.1 };
            if name == NONE {
                continue;
            }
            let target = self.ext_lookup(c as u32, name);
            if target == NONE {
                continue;
            }
            let key = (self.croot[c] as u64) << (sb + 2) | (NS_TYPE as u64) << sb | name as u64;
            self.push_entry(key, res::def(self.croot_def[target as usize]), self.croot[c]);
        }
        let n = self.pre_key.len();
        // Sort contiguous `(key, orig_idx)` pairs in cache instead of indirectly indexing `pre_key` per comparison.
        let mut keyed: Vec<(u64, u32)> =
            self.pre_key.iter().enumerate().map(|(i, &k)| (k, i as u32)).collect();
        keyed.sort_unstable();
        self.ekey = Vec::with_capacity(n);
        self.eval = Vec::with_capacity(n);
        self.evis = Vec::with_capacity(n);
        self.epos = vec![0; n];
        for (e, &(k, o)) in keyed.iter().enumerate() {
            self.ekey.push(k);
            self.eval.push(self.pre_val[o as usize]);
            self.evis.push(self.pre_vis[o as usize]);
            self.epos[o as usize] = e as u32;
        }
        self.seg = vec![(0, 0); self.conts.len()];
        let sh = sb + 2;
        for e in 0..n {
            let c = (self.ekey[e] >> sh) as usize;
            if e == 0 || (self.ekey[e - 1] >> sh) as usize != c {
                self.seg[c].0 = e as u32;
            }
            if e + 1 == n || (self.ekey[e + 1] >> sh) as usize != c {
                self.seg[c].1 = e as u32 + 1;
            }
            if e > 0 && self.ekey[e - 1] == self.ekey[e] {
                self.duplicates += 1;
            }
        }
    }

    /// Adds the synthetic prelude imports (first), the real ones, and the glob table.
    pub fn finish_imports(&mut self, real: Vec<Imp>) {
        let nc = self.n_crates;
        let mut all = Vec::with_capacity(nc + real.len());
        for c in 0..nc {
            let (ok, segs) = self.synth[c];
            let mut flags = imp::GLOB | imp::PRELUDE;
            if !ok || self.explicit_pre[c] {
                flags |= imp::INACTIVE;
            }
            all.push(Imp {
                flags,
                module: self.croot[c],
                vis: PUBLIC,
                name: NONE,
                segs: if ok { segs.to_vec() } else { vec![] },
                krate: c as u32,
                leaf: NONE,
                ebase: NONE,
                gp: NONE,
            });
            let none = !ok && !self.explicit_pre[c];
            self.cprelude[c] = if none { NONE } else { 0 };
        }
        all.extend(real);
        // Entry positions were recorded as original indices; map them to sorted positions lazily via `epos`.
        let mut globs: Vec<(u32, u32)> = Vec::new();
        for (ik, im) in all.iter().enumerate() {
            if im.flags & imp::GLOB != 0 && im.flags & imp::PRELUDE == 0 {
                globs.push((im.module, ik as u32));
            }
        }
        globs.sort_unstable();
        self.gseg = vec![(0, 0); self.conts.len()];
        self.glob0.reserve(globs.len());
        for (gp, &(c, ik)) in globs.iter().enumerate() {
            self.glob0.push((c, all[ik as usize].vis, ik));
            all[ik as usize].gp = gp as u32;
            if gp == 0 || globs[gp - 1].0 != c {
                self.gseg[c as usize].0 = gp as u32;
            }
            if gp + 1 == globs.len() || globs[gp + 1].0 != c {
                self.gseg[c as usize].1 = gp as u32 + 1;
            }
        }
        self.gtarget = vec![0; globs.len()];
        self.istate = vec![false; all.len()];
        self.imports = all;
    }
}
