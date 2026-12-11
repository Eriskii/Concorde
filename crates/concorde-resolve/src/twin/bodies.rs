//! Twin of `res_body_count` and `res_body_paths` (`shaders/bodies.metal`): one call is one GPU thread, one body.

use super::look::Tab;
use super::paths::{PathOut, def_attrs_of, def_kind_of, def_of_node0, find_child};
use super::scope::{
    NameCache, block_has_scope_items, def_site_retry, node_words, param_pattern, resolve_words, use_leaf_res,
};
use super::{Meter, class};
use crate::consts::{NONE, NS_TYPE, NS_VALUE, bst, da, dk, fuel, ovf, pf, res, seg};
use concorde_lex::sym;
use concorde_syntax::ast as k;

pub use super::paths::Arena;

/// Nested blocks with items or `use`s a body thread keeps in scope.
pub const BODY_BLOCKS: usize = 16;

pub(super) const fn kk(x: u16) -> u32 {
    x as u32
}

fn body_path_kind(x: u32) -> bool {
    x == kk(k::E_PATH)
        || x == kk(k::TY_PATH)
        || x == kk(k::TRAIT_BOUND)
        || x == kk(k::PAT_PATH)
        || x == kk(k::PAT_IDENT)
        || x == kk(k::E_FIELD_INIT)
        || x == kk(k::PAT_FIELD)
}

/// `is_def_kind` (`common.metal`).
pub(super) fn is_def_kind(x: u32) -> bool {
    [
        k::MOD,
        k::EXTERN_CRATE,
        k::FN,
        k::STRUCT,
        k::UNION,
        k::ENUM,
        k::TRAIT,
        k::IMPL,
        k::TYPE_ALIAS,
        k::CONST,
        k::STATIC,
        k::EXTERN_BLOCK,
        k::MACRO_RULES,
        k::MACRO2,
        k::VARIANT,
        k::FIELD,
        k::TYPE_PARAM,
        k::CONST_PARAM,
    ]
    .iter()
    .any(|&d| kk(d) == x)
}

/// Whether node `i` of kind `x` gets a record (shorthand field patterns and initialisers only; the leaves of `use`
/// trees, not their groups).
fn gets_record(a: &Arena<'_>, i: u32, x: u32) -> bool {
    let fl = a.flags(i);
    if x == kk(k::USE_TREE) {
        return fl & k::F_GROUP == 0;
    }
    if !body_path_kind(x) {
        return false;
    }
    if x == kk(k::E_FIELD_INIT) && fl & k::F_FI_SHORTHAND == 0 {
        return false;
    }
    if x == kk(k::PAT_FIELD) && fl & k::F_SHORTHAND == 0 {
        return false;
    }
    true
}

/// `res_body_count`: the number of records of body `b` (nested items' bodies are their own) and a bound on its locals
/// (the identifier and shorthand field patterns of the body and of the owner fn's parameters). Out of fuel:
/// `ovf::FUEL` in `o` (the kernel ORs it into one status word for all bodies).
pub fn body_count(a: &Arena<'_>, b: u32, m: &mut Meter, o: &mut u32) -> (u32, u32) {
    let end = b.wrapping_add(a.size(b));
    let (mut cnt, mut nloc, mut f) = (0u32, 0u32, 0u32);
    let mut i = b + 1;
    while i < end {
        f += 1;
        if f > fuel::WALK {
            *o |= ovf::FUEL;
            break;
        }
        let x = a.kind(i);
        if x == kk(k::FN_BODY) || x == kk(k::CONST_INIT) {
            i = i.wrapping_add(a.size(i));
            continue;
        }
        if gets_record(a, i, x) {
            cnt += 1;
            if x == kk(k::PAT_IDENT) || x == kk(k::PAT_FIELD) {
                nloc += 1;
            }
        }
        i += 1;
    }
    m.note(class::WALK, f);
    let mut up = a.parent[b as usize];
    let mut fu = 0;
    while up != NONE && !is_def_kind(a.kind(up)) {
        fu += 1;
        if fu > fuel::UP {
            *o |= ovf::FUEL;
            up = NONE;
            break;
        }
        up = a.parent[up as usize];
    }
    m.note(class::UP, fu);
    if up != NONE && a.kind(up) == kk(k::FN) {
        let params = find_child(a, up, kk(k::PARAMS), o, m);
        if params != NONE {
            let pend = params.wrapping_add(a.size(params));
            let mut pr = params + 1;
            let mut fp = 0;
            while pr < pend {
                fp += 1;
                if fp > fuel::KIDS {
                    *o |= ovf::FUEL;
                    break;
                }
                let cur = pr;
                pr = pr.wrapping_add(a.size(cur));
                if a.kind(cur) != kk(k::PARAM) {
                    continue;
                }
                let pat = param_pattern(a, cur, o, m);
                if pat == NONE {
                    continue;
                }
                let pe = pat.wrapping_add(a.size(pat));
                let mut i = pat;
                let mut fq = 0;
                while i < pe {
                    fq += 1;
                    if fq > fuel::KIDS {
                        *o |= ovf::FUEL;
                        break;
                    }
                    let x = a.kind(i);
                    if gets_record(a, i, x) {
                        cnt += 1;
                        if x == kk(k::PAT_IDENT) || x == kk(k::PAT_FIELD) {
                            nloc += 1;
                        }
                    }
                    i += 1;
                }
                m.note(class::KIDS, fq);
            }
            m.note(class::KIDS, fp);
        }
    }
    (cnt, nloc)
}

/// The locals in scope of one body thread: `(name, binding node, visible from node, scope end node)`.
struct Locals {
    l: Vec<[u32; 4]>,
    nl: usize,
}

impl Locals {
    /// `add_local`: compacts expired locals first when the slice is full; false on overflow.
    fn add(&mut self, name: u32, node: u32, vis_from: u32, scope_end: u32, now: u32) -> bool {
        let cap = self.l.len();
        if self.nl >= cap {
            let mut w = 0;
            for r in 0..self.nl {
                let x = self.l[r];
                if x[3] > now {
                    self.l[w] = x;
                    w += 1;
                }
            }
            self.nl = w;
            if self.nl >= cap {
                return false;
            }
        }
        self.l[self.nl] = [name, node, vis_from, scope_end];
        self.nl += 1;
        true
    }
}

/// `res_body_paths`: the records of body `b` (at most `cnt`, the count pass's number) appended to `out`; returns the
/// body's `bst` bits.
pub fn body_paths(
    t: &Tab<'_>,
    a: &Arena<'_>,
    d0: &[[u32; 4]],
    crates: &[[u32; 4]],
    b: u32,
    cnt_max: u32,
    locals_cap: usize,
    out: &mut Vec<[u32; 3]>,
    m: &mut Meter,
) -> u32 {
    let first_out = out.len();
    let mut o = 0u32;
    let mut st = 0u32;
    // Owner: the nearest def above the body leaf.
    let mut up = a.parent[b as usize];
    let mut f = 0;
    while up != NONE && !is_def_kind(a.kind(up)) {
        f += 1;
        if f > fuel::UP {
            o |= ovf::FUEL;
            up = NONE;
            break;
        }
        up = a.parent[up as usize];
    }
    m.note(class::UP, f);
    let d = if up == NONE { NONE } else { def_of_node0(d0, up) };
    let end = b.wrapping_add(a.size(b));
    if d == NONE {
        out.resize(first_out + cnt_max as usize, [0; 3]);
        return st | bst::OWNER | status_of(o);
    }
    let mut mm = t.d1[d as usize][0];
    let cr = t.d1[d as usize][2];
    if mm == NONE {
        mm = t.d1[d as usize][1];
    }
    let ed = crates[cr as usize][3] & 3;
    let mut lc = Locals { l: vec![[0; 4]; locals_cap], nl: 0 };
    let mut blocks = [0u32; BODY_BLOCKS];
    let mut nb = 0usize;
    let mut nested_until = 0u32;
    let mut nested_def = NONE;
    let mut nested_binds = true;
    let mut self_node = NONE;
    let mut nc = NameCache::new();

    // Items and `use`s of the blocks around the owner (a nested fn sees them, not the locals).
    {
        let mut anc = [0u32; BODY_BLOCKS];
        let mut na = 0usize;
        let mut q = a.parent[up as usize];
        let mut f = 0;
        while q != NONE && na < BODY_BLOCKS {
            f += 1;
            if f > fuel::UP {
                o |= ovf::FUEL;
                break;
            }
            if a.kind(q) == kk(k::E_BLOCK) && block_has_scope_items(a, q, &mut o, m) {
                anc[na] = q;
                na += 1;
            }
            q = a.parent[q as usize];
        }
        m.note(class::UP, f);
        if na == BODY_BLOCKS && q != NONE {
            st |= bst::BLOCKS;
        }
        for r in (1..=na).rev() {
            blocks[nb] = anc[r - 1];
            nb += 1;
        }
    }

    // The patterns of the owner fn's parameters: their bindings are visible in the whole body, their paths resolve in
    // the owner's scope.
    if a.kind(up) == kk(k::FN) {
        let params = find_child(a, up, kk(k::PARAMS), &mut o, m);
        if params != NONE {
            let pend = params.wrapping_add(a.size(params));
            let sp0 = params + 1;
            if sp0 < pend && a.kind(sp0) == kk(k::SELF_PARAM) {
                self_node = sp0;
            }
            let mut pr = params + 1;
            let mut fp = 0;
            while pr < pend {
                fp += 1;
                if fp > fuel::KIDS {
                    o |= ovf::FUEL;
                    break;
                }
                let cur = pr;
                pr = pr.wrapping_add(a.size(cur));
                if a.kind(cur) != kk(k::PARAM) {
                    continue;
                }
                let pat = param_pattern(a, cur, &mut o, m);
                if pat == NONE {
                    continue;
                }
                let pe = pat.wrapping_add(a.size(pat));
                let mut i = pat;
                let mut fq = 0;
                while i < pe {
                    fq += 1;
                    if fq > fuel::KIDS {
                        o |= ovf::FUEL;
                        break;
                    }
                    let x = a.kind(i);
                    if !gets_record(a, i, x) {
                        i += 1;
                        continue;
                    }
                    let mut p;
                    if x == kk(k::PAT_IDENT) || x == kk(k::PAT_FIELD) {
                        let name = a.payload[i as usize];
                        if name != NONE && name != sym::UNDERSCORE {
                            if !lc.add(name, i, 0, end, 0) {
                                st |= bst::LOCALS;
                            }
                            p = PathOut { res: res::make(res::LOCAL, i), rest: 0, flags: 0 };
                        } else {
                            p = PathOut { res: res::make(res::ERR, 0), rest: 0, flags: pf::UNRESOLVED };
                        }
                    } else {
                        let wd = node_words(t, a, i, x, cr, &mut o, m);
                        p = resolve_words(t, a, d0, &wd, 0, &mut nc, &blocks[..nb], d, d, mm, cr, ed, &mut o, m);
                    }
                    if p.rest > pf::REST_MASK {
                        p.rest = pf::REST_MASK;
                    }
                    if out.len() < first_out + cnt_max as usize {
                        out.push([i, p.res, p.flags | p.rest]);
                    } else {
                        st |= bst::OUT;
                    }
                    i += 1;
                }
                m.note(class::KIDS, fq);
            }
            m.note(class::KIDS, fp);
        }
    }

    let mut fw = 0u32;
    let mut i = b + 1;
    while i < end {
        fw += 1;
        if fw > fuel::WALK {
            o |= ovf::FUEL;
            break;
        }
        let x = a.kind(i);
        let fl = a.flags(i);
        if x == kk(k::FN_BODY) || x == kk(k::CONST_INIT) {
            i = i.wrapping_add(a.size(i));
            continue;
        }
        while nb > 0 && i >= blocks[nb - 1].wrapping_add(a.size(blocks[nb - 1])) {
            nb -= 1;
        }
        if is_def_kind(x)
            && x != kk(k::TYPE_PARAM)
            && x != kk(k::CONST_PARAM)
            && x != kk(k::FIELD)
            && x != kk(k::VARIANT)
            && x != kk(k::MACRO_RULES)
        {
            nested_until = nested_until.max(i.wrapping_add(a.size(i)));
            nested_def = def_of_node0(d0, i);
            nested_binds = if x == kk(k::FN) { fl & k::F_HAS_BODY != 0 } else { false };
        }
        let nested = i < nested_until;
        let dd = if nested && nested_def != NONE { nested_def } else { d };
        if x == kk(k::E_BLOCK) {
            if block_has_scope_items(a, i, &mut o, m) {
                if nb < BODY_BLOCKS {
                    blocks[nb] = i;
                    nb += 1;
                } else {
                    st |= bst::BLOCKS;
                }
            }
            i += 1;
            continue;
        }
        if !gets_record(a, i, x) {
            i += 1;
            continue;
        }

        // A `use` leaf of a block: what it imports (body preparation takes the traits it brings into scope). One in a
        // module declared inside the body would resolve in that module, which this thread does not track.
        if x == kk(k::USE_TREE) {
            let mut p = if nested {
                PathOut { res: res::make(res::ERR, 0), rest: 0, flags: pf::UNRESOLVED }
            } else {
                use_leaf_res(t, a, d0, i, d, mm, cr, ed, &mut o, m)
            };
            if p.rest > pf::REST_MASK {
                p.rest = pf::REST_MASK;
            }
            if out.len() < first_out + cnt_max as usize {
                out.push([i, p.res, p.flags | p.rest]);
            } else {
                st |= bst::OUT;
            }
            i += 1;
            continue;
        }

        // 1. The segment words; locals for the first segment, then the scopes around (`resolve_words`).
        let wd = node_words(t, a, i, x, cr, &mut o, m);
        let pbc = wd.pbc;
        let w0 = if wd.cnt > 0 { wd.sw[0] } else { NONE };
        let mut p;
        if x == kk(k::E_PATH) && wd.cnt == 1 && w0 == seg::SELF_MOD && self_node != NONE && !nested {
            p = PathOut { res: res::make(res::LOCAL, self_node), rest: 0, flags: 0 };
        } else {
            let mut first = 0u32;
            if !wd.qself && wd.cnt > 0 && w0 < seg::SPECIAL {
                let ns0 = if wd.cnt == 1 { wd.ns_last } else { NS_TYPE };
                if ns0 == NS_VALUE && !nested && !(x == kk(k::PAT_IDENT) && !pbc) {
                    let mut r = lc.nl;
                    while r > 0 && first == 0 {
                        let l = lc.l[r - 1];
                        if l[0] == w0 && l[2] <= i && i < l[3] && same_local_ctx(a, l[1], i) {
                            first = res::make(res::LOCAL, l[1]);
                        }
                        r -= 1;
                    }
                }
            }
            p = resolve_words(t, a, d0, &wd, first, &mut nc, &blocks[..nb], d, dd, mm, cr, ed, &mut o, m);
            p = def_site_retry(t, a, d0, crates, &wd, i, x, dd, mm, p, &mut o, m);
        }
        // 2. Bindings: an identifier pattern is a fresh binding unless it names a constant or a unit constructor.
        if x == kk(k::PAT_IDENT) || x == kk(k::PAT_FIELD) {
            let mut is_const = false;
            if res::class(p.res) == res::DEF && p.rest == 0 && x == kk(k::PAT_IDENT) && pbc {
                let dr = d0[res::payload(p.res) as usize];
                let dk_ = def_kind_of(dr);
                is_const = matches!(dk_, dk::CONST | dk::CONST_PARAM | dk::VARIANT | dk::STRUCT)
                    && (dk_ == dk::CONST || dk_ == dk::CONST_PARAM || def_attrs_of(dr) & da::HAS_CTOR != 0);
            }
            let name = a.payload[i as usize];
            if !is_const && name != sym::UNDERSCORE && nested && nested_binds {
                // A parameter of a nested fn: a binding of that item (its own body thread sees it as a local).
                p = PathOut { res: res::make(res::LOCAL, i), rest: 0, flags: 0 };
            }
            if !is_const && name != sym::UNDERSCORE && !nested {
                p = PathOut { res: res::make(res::LOCAL, i), rest: 0, flags: 0 };
                let (vf, se) = binding_scope(a, b, i, end, &mut o, m);
                // Alternatives of an or-pattern bind the same name once.
                let mut dup = false;
                for r in (1..=lc.nl).rev() {
                    let l = lc.l[r - 1];
                    if l[0] == name && l[2] == vf && l[3] == se {
                        dup = true;
                        p.res = res::make(res::LOCAL, l[1]);
                        break;
                    }
                }
                if !dup && !lc.add(name, i, vf, se, i) {
                    st |= bst::LOCALS;
                }
            }
        }
        if p.rest > pf::REST_MASK {
            p.rest = pf::REST_MASK;
        }
        if out.len() < first_out + cnt_max as usize {
            out.push([i, p.res, p.flags | p.rest]);
        } else {
            st |= bst::OUT;
        }
        i += 1;
    }
    m.note(class::WALK, fw);
    // The kernel's output slots of records it did not write stay zero.
    out.resize(first_out + cnt_max as usize, [0; 3]);
    st | status_of(o)
}

/// Marks of body-local `macro_rules!` a use's context may lose to see a local (`same_local_ctx`).
pub const LOCAL_MARKS: usize = 8;

/// `same_local_ctx`: hygiene of locals. A use (record node `u`) sees the binding at node `bind` only if their names
/// carry the same syntax context: a local a `macro_rules!` body introduces (`let mut b` in a macro) is invisible to the
/// call site's `b`, and the other way round (rustc compares local names with their contexts). The marks of
/// `macro_rules!` declared inside a body come off the use's context first (`Arena::ctx_strip`, at most `LOCAL_MARKS`):
/// their bodies see the locals around their declaration. The binding's name token follows `ref` and `mut`. Without
/// hygiene every token is in the root context.
pub(super) fn same_local_ctx(a: &Arena<'_>, bind: u32, u: u32) -> bool {
    if a.tok_ctx.is_empty() {
        return true;
    }
    let fl = a.flags(bind);
    let name_tok = a.tok_lo[bind as usize] + (fl & k::F_PAT_REF != 0) as u32 + (fl & k::F_PAT_MUT != 0) as u32;
    let b = a.tok_ctx[name_tok as usize];
    let mut c = a.tok_ctx[a.tok_lo[u as usize] as usize];
    for _ in 0..LOCAL_MARKS {
        if c == b {
            return true;
        }
        let p = a.ctx_strip.get(c as usize).copied().unwrap_or(NONE);
        if p == NONE {
            return false;
        }
        c = p;
    }
    c == b
}

pub(super) fn status_of(o: u32) -> u32 {
    (if o & ovf::DEPTH != 0 { bst::DEPTH } else { 0 }) | (if o & ovf::FUEL != 0 { bst::FUEL } else { 0 })
}

/// Where binding node `i` (inside body `b`, which ends at `end`) becomes visible and where its scope ends: a `let`
/// binds after the statement until the end of its block, a match arm from its pattern on, closure parameters in the
/// closure, a `for` pattern in the loop body, `if let` / `while let` bindings after the `let` until the end of the then
/// block (the loop block), or until the end of the arm for an `if let` guard.
fn binding_scope(a: &Arena<'_>, b: u32, i: u32, end: u32, o: &mut u32, m: &mut Meter) -> (u32, u32) {
    let mut owner = a.parent[i as usize];
    let mut f = 0;
    while owner != NONE && owner > b {
        f += 1;
        if f > fuel::UP {
            *o |= ovf::FUEL;
            owner = NONE;
            break;
        }
        let ok = a.kind(owner);
        if ok == kk(k::STMT_LET)
            || ok == kk(k::ARM)
            || ok == kk(k::E_CLOSURE)
            || ok == kk(k::E_FOR)
            || ok == kk(k::E_LET)
        {
            break;
        }
        owner = a.parent[owner as usize];
    }
    m.note(class::UP, f);
    let (mut vf, mut se) = (i + 1, end);
    let ok = if owner != NONE && owner > b { a.kind(owner) } else { 0 };
    let oend = if owner != NONE { owner.wrapping_add(a.size(owner)) } else { 0 };
    if ok == kk(k::STMT_LET) {
        vf = oend;
        let blk = a.parent[owner as usize];
        se = blk.wrapping_add(a.size(blk));
    } else if ok == kk(k::ARM) || ok == kk(k::E_CLOSURE) {
        // From the pattern on: the same start for every alternative of an or-pattern, so they bind the name once.
        vf = owner + 1;
        se = oend;
    } else if ok == kk(k::E_FOR) {
        let (mut last, mut c) = (owner + 1, owner + 1);
        let mut f = 0;
        while c < oend {
            f += 1;
            if f > fuel::KIDS {
                *o |= ovf::FUEL;
                break;
            }
            last = c;
            c = c.wrapping_add(a.size(c));
        }
        m.note(class::KIDS, f);
        vf = last;
        se = oend;
    } else if ok == kk(k::E_LET) {
        // After the `let` expression, until the end of the then block (while: the loop block).
        vf = oend;
        let mut q = a.parent[owner as usize];
        let mut f = 0;
        while q != NONE && q > b && a.kind(q) != kk(k::E_IF) && a.kind(q) != kk(k::E_WHILE) && a.kind(q) != kk(k::ARM) {
            f += 1;
            if f > fuel::UP {
                *o |= ovf::FUEL;
                q = NONE;
                break;
            }
            q = a.parent[q as usize];
        }
        m.note(class::UP, f);
        se = vf;
        if q != NONE && q > b {
            let qend = q.wrapping_add(a.size(q));
            let mut c = q + 1;
            let mut f = 0;
            if a.kind(q) == kk(k::ARM) {
                // An `if let` guard: its bindings are visible in the arm's body.
                se = qend;
            } else if a.kind(q) == kk(k::E_WHILE) {
                let mut lc = q + 1;
                while c < qend {
                    f += 1;
                    if f > fuel::KIDS {
                        *o |= ovf::FUEL;
                        break;
                    }
                    lc = c;
                    c = c.wrapping_add(a.size(c));
                }
                se = lc.wrapping_add(a.size(lc));
            } else {
                se = qend;
                let mut in_cond = false;
                while c < qend {
                    f += 1;
                    if f > fuel::KIDS {
                        *o |= ovf::FUEL;
                        break;
                    }
                    let cur = c;
                    c = c.wrapping_add(a.size(cur));
                    if cur <= owner && owner < cur.wrapping_add(a.size(cur)) {
                        in_cond = true;
                        continue;
                    }
                    if in_cond && a.kind(cur) == kk(k::E_BLOCK) {
                        se = cur.wrapping_add(a.size(cur));
                        break;
                    }
                }
            }
            m.note(class::KIDS, f);
        }
    }
    (vf, se)
}
