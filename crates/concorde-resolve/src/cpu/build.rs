//! CPU version, part 1: scan the arena, number the defs, build containers, visibilities and name table entries.
//! Mirrors `shaders/{select,defs,conts,vis,entries,imports_prep}.metal`.

use crate::consts::{NONE, da, wk};
use crate::input::ResolveInput;
use concorde_lex::sym;
use concorde_syntax::ast as k;

pub(super) const IF_DEF: u32 = 1;
pub(super) const IF_IMP: u32 = 2;
pub(super) const IF_GLOB: u32 = 4;
pub(super) const IF_CONT: u32 = 8;
pub(super) const IF_CTX_SHIFT: u32 = 4;
pub(super) const IF_NENT_SHIFT: u32 = 6;
pub(super) const IF_CTOR: u32 = 512;
/// Placeholder name of an `as _` import until its index is known.
pub const GENSYM: u32 = u32::MAX - 1;

pub struct Arena<'a> {
    pub head: &'a [u32],
    pub parent: &'a [u32],
    pub size: &'a [u32],
    pub payload: &'a [u32],
    pub dead: Option<&'a [u32]>,
    pub n: usize,
    /// `tok_lo` and the hygiene columns (`tok_ctx`, `ctx_crate`): the crate a `$crate` segment names.
    pub tok_lo: &'a [u32],
    pub hyg: Option<(&'a [u32], &'a [u32])>,
}

impl<'a> Arena<'a> {
    pub fn of(input: &'a ResolveInput) -> Self {
        let a = &input.arena;
        let n = match a.n_nodes {
            concorde_gpu::Len::Host(n) => n,
            concorde_gpu::Len::Device { count, at, .. } => count.as_slice()[at] as usize,
        };
        Arena {
            head: a.head.as_slice(),
            parent: a.parent.as_slice(),
            size: a.size.as_slice(),
            payload: a.payload.as_slice(),
            dead: input.dead.map(|d| d.as_slice()),
            n,
            tok_lo: a.tok_lo.as_slice(),
            hyg: input.hygiene.as_ref().map(|h| (h.tok_ctx.as_slice(), h.ctx_crate.as_slice())),
        }
    }
    pub fn kind(&self, i: u32) -> u32 {
        self.head[i as usize] & 0xFFFF
    }
    pub fn flags(&self, i: u32) -> u32 {
        self.head[i as usize] >> 16
    }
    pub fn find_child(&self, i: u32, kind: u32) -> u32 {
        let (end, mut c, mut seen) = (i + self.size[i as usize], i + 1, 0);
        while c < end && seen < 16 {
            let ck = self.kind(c);
            if ck == kind {
                return c;
            }
            if ck != k::ATTR as u32 {
                seen += 1;
            }
            c = c.saturating_add(self.size[c as usize].max(1));
        }
        NONE
    }
    pub fn attr_bits(&self, i: u32, w: &[u32]) -> u32 {
        let (end, mut c, mut bits) = (i + self.size[i as usize], i + 1, 0);
        while c < end && self.kind(c) == k::ATTR as u32 {
            let s = self.payload[c as usize];
            if s != NONE {
                for (sym, bit) in [
                    (wk::MACRO_EXPORT, da::MACRO_EXPORT),
                    (wk::MACRO_USE, da::MACRO_USE),
                    (wk::PRELUDE_IMPORT, da::PRELUDE_IMPORT),
                    (wk::NON_EXHAUSTIVE, da::NON_EXHAUSTIVE),
                    (wk::NO_IMPLICIT_PRELUDE, da::NO_IMPLICIT_PRELUDE),
                    (wk::BUILTIN_MACRO, da::BUILTIN_MACRO),
                ] {
                    if s == w[sym] {
                        bits |= bit;
                    }
                }
            }
            c = c.saturating_add(self.size[c as usize].max(1));
        }
        bits
    }
}

fn is_item_kind(kind: u32, fl: u32) -> bool {
    let kk = kind as u16;
    match kk {
        k::FILE
        | k::MOD
        | k::EXTERN_CRATE
        | k::FN
        | k::STRUCT
        | k::UNION
        | k::ENUM
        | k::TRAIT
        | k::IMPL
        | k::TYPE_ALIAS
        | k::CONST
        | k::STATIC
        | k::EXTERN_BLOCK
        | k::MACRO_RULES
        | k::MACRO2
        | k::VARIANT
        | k::FIELD
        | k::TYPE_PARAM
        | k::CONST_PARAM => true,
        k::USE_TREE => fl & k::F_GROUP == 0,
        _ => false,
    }
}

pub(super) fn is_def_kind(kind: u32) -> bool {
    kind != k::FILE as u32 && kind != k::USE_TREE as u32 && is_item_kind(kind, 0)
}

pub struct Item {
    pub node: u32,
    pub flags: u32,
    pub pnode: u32,
}

pub struct Scan {
    pub items: Vec<Item>,
    pub paths: Vec<u32>,
}

pub fn scan(a: &Arena, input: &ResolveInput) -> Scan {
    let w = &input.wk.syms;
    let mut items = Vec::new();
    let mut paths = Vec::new();
    // Open def / FILE ancestors: (end, node, nearest def ancestor of that node).
    let mut stack: Vec<(u32, u32, u32)> = Vec::new();
    let mut dead_until = 0u32;
    let roots: Vec<u32> = input.crates.iter().map(|c| c.root_node).collect();
    for i in 0..a.n as u32 {
        while stack.last().is_some_and(|s| s.0 <= i) {
            stack.pop();
        }
        if let Some(d) = a.dead {
            if d[i as usize] != 0 {
                dead_until = dead_until.max(i + a.size[i as usize]);
            }
        }
        let alive = i >= dead_until;
        let (kind, fl) = (a.kind(i), a.flags(i));
        let is_item = is_item_kind(kind, fl);
        let is_path = kind == k::TY_PATH as u32 || kind == k::TRAIT_BOUND as u32;
        let up = stack.last().map(|s| (s.1, s.2));
        if alive && is_path {
            paths.push(i);
        }
        if alive && is_item {
            let pn = if kind == k::FILE as u32 { NONE } else { up.map_or(NONE, |u| u.0) };
            let pk = if pn == NONE { 0 } else { a.kind(pn) };
            let (mut ek, _) = (pk, 0);
            if pk == k::EXTERN_BLOCK as u32 && [k::FN, k::STATIC, k::TYPE_ALIAS].contains(&(kind as u16)) {
                let en = up.map_or(NONE, |u| u.1);
                ek = if en == NONE { 0 } else { a.kind(en) };
            }
            let ctx = if ek == k::MOD as u32 || ek == k::FILE as u32 {
                1
            } else if ek == k::TRAIT as u32 {
                2
            } else if ek == k::ENUM as u32 {
                3
            } else {
                0
            };
            let root = kind == k::FILE as u32 && roots.contains(&i);
            let is_def = if kind == k::FILE as u32 { root } else { is_def_kind(kind) };
            let is_imp = kind == k::USE_TREE as u32 && ctx == 1;
            let is_glob = is_imp && fl & k::F_GLOB != 0;
            let is_cont = is_def && [k::MOD, k::ENUM, k::TRAIT, k::FILE].contains(&(kind as u16));
            let ctor = (kind == k::STRUCT as u32 || kind == k::VARIANT as u32) && fl & k::F_NAMED == 0;
            let name = a.payload[i as usize];
            let nent = match kind as u16 {
                k::STRUCT => {
                    if ctx == 1 {
                        1 + ctor as u32
                    } else {
                        0
                    }
                }
                k::UNION | k::ENUM | k::TRAIT | k::MOD | k::MACRO2 | k::STATIC => (ctx == 1) as u32,
                k::FN | k::TYPE_ALIAS => (ctx == 1 || ctx == 2) as u32,
                k::CONST => ((ctx == 1 || ctx == 2) && name != sym::UNDERSCORE) as u32,
                k::MACRO_RULES => {
                    if ctx == 1 {
                        1 + (a.attr_bits(i, w) & da::MACRO_EXPORT != 0) as u32
                    } else {
                        0
                    }
                }
                k::VARIANT => {
                    if ctx == 3 {
                        1 + ctor as u32
                    } else {
                        0
                    }
                }
                k::EXTERN_CRATE => {
                    let nm = a.find_child(i, k::NAME as u32);
                    let alias = if nm == NONE { NONE } else { a.payload[nm as usize] };
                    (ctx == 1 && alias != sym::UNDERSCORE) as u32
                }
                k::USE_TREE if is_imp && !is_glob => 3,
                _ => 0,
            };
            let flags = (is_def as u32 * IF_DEF)
                | (is_imp as u32 * IF_IMP)
                | (is_glob as u32 * IF_GLOB)
                | (is_cont as u32 * IF_CONT)
                | (ctx << IF_CTX_SHIFT)
                | (nent << IF_NENT_SHIFT)
                | (ctor as u32 * IF_CTOR);
            items.push(Item { node: i, flags, pnode: pn });
        }
        if (is_def_kind(kind) || kind == k::FILE as u32) && a.size[i as usize] > 1 {
            stack.push((i + a.size[i as usize], i, up.map_or(NONE, |u| u.0)));
        }
    }
    Scan { items, paths }
}
