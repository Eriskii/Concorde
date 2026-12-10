//! Host-side views of a `Resolved`: decoded defs, def paths, name table entries and imports. Used by tests, the
//! oracle comparison and debugging; nothing here is on the critical path. Valid after the producing batch completed.

use crate::consts::{ABSENT, NONE, NS_MACRO, NS_TYPE, NS_VALUE, PUBLIC, da, dk, res, slot};
use crate::tables::Resolved;

/// One def, decoded.
#[derive(Clone, Copy, Debug)]
pub struct Def {
    pub id: u32,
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

impl Def {
    pub fn is_container(&self) -> bool {
        self.cidx != NONE
    }
    pub fn has_ctor(&self) -> bool {
        self.attrs & da::HAS_CTOR != 0
    }
}

fn decode_def(d: u32, i0: [u32; 4], i1: [u32; 4], vis: u32) -> Def {
    Def {
        id: d,
        node: i0[0],
        kind: i0[1] & 0xFF,
        attrs: (i0[1] >> 8) & 0xFF,
        name: i0[2],
        parent: i0[3],
        module: i1[0],
        cidx: i1[1],
        krate: i1[2],
        vis,
    }
}

/// One import record, decoded.
#[derive(Clone, Debug)]
pub struct Import {
    pub index: usize,
    pub flags: u32,
    pub module: u32,
    pub vis: u32,
    pub name: u32,
    pub segs: Vec<u32>,
    pub krate: u32,
    pub leaf: u32,
    pub done: bool,
    /// Resolution per namespace (type, value, macro): 0 pending, `ABSENT`, or a `Res`; globs: `[target + 1, ..]`.
    pub res: [u32; 3],
}

impl Resolved {
    pub fn n(&self, s: usize) -> usize {
        self.counts.as_slice()[s] as usize
    }

    pub fn def(&self, d: u32) -> Def {
        let i = d as usize;
        decode_def(d, self.d0.as_slice()[i], self.d1.as_slice()[i], self.dvis.as_slice()[i])
    }

    pub fn defs(&self) -> Vec<Def> {
        // The buffers are looked up once (each `as_slice` is a Metal call).
        let (d0, d1, vis) = (self.d0.as_slice(), self.d1.as_slice(), self.dvis.as_slice());
        (0..self.n(slot::DEFS)).map(|i| decode_def(i as u32, d0[i], d1[i], vis[i])).collect()
    }

    /// DefId of container `c`.
    pub fn cont_def(&self, c: u32) -> u32 {
        self.cont_def.as_slice()[c as usize]
    }

    /// `a::b::c` for def `d`, with `name` turning symbol ids into text. The crate root is its crate's name.
    pub fn def_path(&self, d: u32, name: &dyn Fn(u32) -> String) -> String {
        let mut parts = Vec::new();
        let mut cur = d;
        while cur != NONE {
            let def = self.def(cur);
            let label = match def.kind {
                dk::IMPL => format!("{{impl#{}}}", def.node),
                dk::FOREIGN_MOD => format!("{{extern#{}}}", def.node),
                _ if def.name == NONE => format!("{{{}#{}}}", dk::NAMES[def.kind as usize], def.node),
                _ => name(def.name),
            };
            parts.push(label);
            cur = def.parent;
        }
        parts.reverse();
        parts.join("::")
    }

    /// Text of a `Res`.
    pub fn res_text(&self, r: u32, name: &dyn Fn(u32) -> String) -> String {
        match res::class(r) {
            0 => "?".into(),
            res::DEF => {
                let d = res::payload(r);
                format!("{} {}", dk::NAMES[self.def(d).kind as usize], self.def_path(d, name))
            }
            res::PRIM => format!("prim {}", crate::consts::PRIM_NAMES[res::payload(r) as usize]),
            res::SELF_TY_PARAM => format!("Self(trait {})", self.def_path(res::payload(r), name)),
            res::SELF_TY_ALIAS => format!("Self(alias {})", self.def_path(res::payload(r), name)),
            res::LOCAL => format!("local@{}", res::payload(r)),
            res::SELF_CTOR => format!("Self::ctor({})", self.def_path(res::payload(r), name)),
            _ => "err".into(),
        }
    }

    /// Sorted name table entries `(container, ns, name, res, vis)`.
    pub fn entries(&self) -> Vec<(u32, u32, u32, u32, u32)> {
        let n = self.n(slot::ENTRIES);
        let sh = self.params.sym_bits;
        let (k, v, vis) = (self.ekey.as_slice(), self.eval.as_slice(), self.evis.as_slice());
        (0..n)
            .map(|e| {
                let key = k[e];
                ((key >> (sh + 2)) as u32, ((key >> sh) & 3) as u32, (key & ((1u64 << sh) - 1)) as u32, v[e], vis[e])
            })
            .collect()
    }

    /// Looks `name` up as an explicit entry of container `c` (no globs, no preludes): the first resolved one.
    pub fn explicit(&self, c: u32, ns: u32, name: u32) -> Option<u32> {
        self.entries().iter().find(|e| e.0 == c && e.1 == ns && e.2 == name && e.3 != 0 && e.3 != ABSENT).map(|e| e.3)
    }

    pub fn imports(&self) -> Vec<Import> {
        let n = self.n(slot::IMPORTS);
        let (i0, i1, i2) = (self.imp0.as_slice(), self.imp1.as_slice(), self.imp2.as_slice());
        let st = self.istate.as_slice();
        let (epos, eval) = (self.epos.as_slice(), self.eval.as_slice());
        (0..n)
            .map(|k| {
                let (a, b, c) = (i0[k], i1[k], i2[k]);
                let segs = self.segw.as_slice()[b[0] as usize..(b[0] + b[1]) as usize].to_vec();
                let mut res = [0; 3];
                if a[0] & crate::consts::imp::GLOB == 0 && b[2] != NONE {
                    for ns in 0..3 {
                        res[ns] = eval[epos[b[2] as usize + ns] as usize];
                    }
                } else if a[0] & crate::consts::imp::GLOB != 0 {
                    let gp = self.gp_of_imp.as_slice()[k];
                    if a[0] & crate::consts::imp::PRELUDE != 0 {
                        res[0] = self.cprelude.as_slice()[b[3] as usize];
                    } else if (gp as usize) < self.n(slot::GLOBS) {
                        res[0] = self.gtarget.as_slice()[gp as usize];
                    }
                }
                Import {
                    index: k,
                    flags: a[0],
                    module: a[1],
                    vis: a[2],
                    name: a[3],
                    segs,
                    krate: b[3],
                    leaf: c[0],
                    done: st[k] != 0,
                    res,
                }
            })
            .collect()
    }

    /// Header paths: `(node, res, flags)` in arena order; `flags & pf::REST_MASK` segments are left unresolved.
    pub fn paths(&self) -> Vec<(u32, u32, u32)> {
        let n = self.n(slot::PATHS);
        let (nodes, res, fl) = (self.pnode.as_slice(), self.pres.as_slice(), self.pflags.as_slice());
        (0..n).map(|p| (nodes[p], res[p], fl[p])).collect()
    }

    /// Text of a path of segment words.
    pub fn segs_text(&self, segs: &[u32], name: &dyn Fn(u32) -> String) -> String {
        use crate::consts::seg;
        segs.iter()
            .map(|&s| match s {
                seg::ROOT => String::new(),
                seg::CRATE => "crate".into(),
                seg::SELF_MOD => "self".into(),
                seg::SUPER => "super".into(),
                seg::SELF_TY => "Self".into(),
                s if s & 0xFF00_0000 == seg::DOLLAR => format!("$crate#{}", s & 0xFFFFFF),
                s => name(s),
            })
            .collect::<Vec<_>>()
            .join("::")
    }

    /// `pub`, or the path of the module a visibility is restricted to.
    pub fn vis_text(&self, vis: u32, name: &dyn Fn(u32) -> String) -> String {
        if vis == PUBLIC {
            "pub".into()
        } else if vis == NONE {
            "-".into()
        } else {
            format!("pub(in {})", self.def_path(self.cont_def(vis), name))
        }
    }

    /// Namespace names for printing.
    pub fn ns_name(ns: u32) -> &'static str {
        match ns {
            NS_TYPE => "type",
            NS_VALUE => "value",
            NS_MACRO => "macro",
            _ => "?",
        }
    }
}
