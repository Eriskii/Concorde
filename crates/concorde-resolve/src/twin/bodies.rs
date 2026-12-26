//! Twin of `res_body_count` and `res_body_paths` (`shaders/bodies.metal`): one call is one GPU thread, one body.

use super::locals::{Locals, binding_scope, name_ctx, same_local_ctx, status_of};
use super::look::Tab;
use super::paths::{ModCache, PathOut, def_attrs_of, def_has_generics, def_kind_of, def_of_node0, find_child};
use super::scope::{
    BlockGlobs, FAST_NAME_CACHE, NAME_CACHE, NameCache, Words, block_scope_mask, def_site_retry, module_scope,
    node_words_into, param_pattern, resolve_words_fast, use_leaf_res,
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

#[inline(always)]
fn body_path_kind(x: u32) -> bool {
    const fn bit_mask(kinds: &[u16]) -> [u64; 4] {
        let mut m = [0u64; 4];
        let mut i = 0;
        while i < kinds.len() {
            let k = kinds[i] as usize;
            assert!(k < 256);
            m[k >> 6] |= 1u64 << (k & 63);
            i += 1;
        }
        m
    }
    const M: [u64; 4] = bit_mask(&[
        k::E_PATH,
        k::TY_PATH,
        k::TRAIT_BOUND,
        k::PAT_PATH,
        k::PAT_IDENT,
        k::E_FIELD_INIT,
        k::PAT_FIELD,
    ]);
    x < 256 && ((M[(x >> 6) as usize] >> (x & 63)) & 1) != 0
}

/// `is_def_kind` (`common.metal`).
#[inline]
pub(super) fn is_def_kind(x: u32) -> bool {
    const M: u64 = (1u64 << k::MOD)
        | (1u64 << k::EXTERN_CRATE)
        | (1u64 << k::FN)
        | (1u64 << k::STRUCT)
        | (1u64 << k::UNION)
        | (1u64 << k::ENUM)
        | (1u64 << k::TRAIT)
        | (1u64 << k::IMPL)
        | (1u64 << k::TYPE_ALIAS)
        | (1u64 << k::CONST)
        | (1u64 << k::STATIC)
        | (1u64 << k::EXTERN_BLOCK)
        | (1u64 << k::MACRO_RULES)
        | (1u64 << k::MACRO2)
        | (1u64 << k::VARIANT)
        | (1u64 << k::FIELD)
        | (1u64 << k::TYPE_PARAM)
        | (1u64 << k::CONST_PARAM);
    x < 64 && ((M >> x) & 1) != 0
}

/// The owner of body leaf `b`: the nearest def node above it (`NONE` if there is none or the walk runs out of fuel).
pub(super) fn owner_node(a: &Arena<'_>, b: u32, o: &mut u32, m: &mut Meter) -> u32 {
    let mut up = a.parent[b as usize];
    let mut f = 0;
    while up != NONE && !is_def_kind(a.kind(up)) {
        f += 1;
        if f > fuel::UP {
            *o |= ovf::FUEL;
            up = NONE;
            break;
        }
        up = a.parent[up as usize];
    }
    m.note(class::UP, f);
    up
}

/// The module scope (the def's module, or its container), crate and edition of def `d`.
pub(super) fn def_scope(t: &Tab<'_>, crates: &[[u32; 4]], d: u32) -> (u32, u32, u32) {
    let d1 = t.d1[d as usize];
    let mm = if d1[0] == NONE { d1[1] } else { d1[0] };
    (mm, d1[2], crates[d1[2] as usize][3] & 3)
}

/// The blocks with items or `use`s around the owner node `up`, outermost first, into `blocks` (their number; past
/// `BODY_BLOCKS`, `bst::BLOCKS` in `st`). A module declared in a body starts a new scope: the walk stops there.
pub(super) fn outer_blocks(
    a: &Arena<'_>,
    up: u32,
    blocks: &mut [(u32, u32); BODY_BLOCKS],
    st: &mut u32,
    o: &mut u32,
    m: &mut Meter,
) -> usize {
    let mut anc = [(0u32, 0u32); BODY_BLOCKS];
    let mut na = 0usize;
    let mut q = a.parent[up as usize];
    let mut f = 0;
    while q != NONE && na < BODY_BLOCKS {
        f += 1;
        if f > fuel::UP {
            *o |= ovf::FUEL;
            break;
        }
        if a.kind(q) == kk(k::MOD) {
            break;
        }
        if a.kind(q) == kk(k::E_BLOCK) {
            let bm = block_scope_mask(a, q, o, m);
            if bm != 0 {
                anc[na] = (q, bm);
                na += 1;
            }
        }
        q = a.parent[q as usize];
    }
    m.note(class::UP, f);
    if na == BODY_BLOCKS && q != NONE {
        *st |= bst::BLOCKS;
    }
    for r in 0..na {
        blocks[r] = anc[na - 1 - r];
    }
    na
}

/// All AST kinds that `body_paths_core`'s main walk acts on (`FN_BODY`, `CONST_INIT`, `starts_nested_item`,
/// `E_BLOCK`, `USE_TREE`, and `body_path_kind`), packed into one compile-time 256-bit mask so `SINGLE` mode skips
/// ~75% of expression/stmt/arg nodes in 4 instructions before touching `nb`, `nl`, or `nested_item` checks.
const BODY_WALK_MASK: [u64; 4] = {
    const KINDS: &[u16] = &[
        k::FN_BODY,
        k::CONST_INIT,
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
        k::MACRO2,
        k::E_BLOCK,
        k::USE_TREE,
        k::E_PATH,
        k::TY_PATH,
        k::TRAIT_BOUND,
        k::PAT_PATH,
        k::PAT_IDENT,
        k::E_FIELD_INIT,
        k::PAT_FIELD,
    ];
    let mut m = [0u64; 4];
    let mut i = 0;
    while i < KINDS.len() {
        let kd = KINDS[i] as usize;
        assert!(kd < 256);
        m[kd >> 6] |= 1u64 << (kd & 63);
        i += 1;
    }
    m
};

#[inline(always)]
fn body_walk_interesting(x: u32) -> bool {
    x < 256 && ((BODY_WALK_MASK[(x >> 6) as usize] >> (x & 63)) & 1) != 0
}

/// Whether a node of kind `x` inside a body starts an item whose paths resolve in its own scope (not a generic
/// parameter, field, variant or `macro_rules`).
#[inline(always)]
pub(super) fn starts_nested_item(x: u32) -> bool {
    is_def_kind(x)
        && x != kk(k::TYPE_PARAM)
        && x != kk(k::CONST_PARAM)
        && x != kk(k::FIELD)
        && x != kk(k::VARIANT)
        && x != kk(k::MACRO_RULES)
}

/// Appends the record of node `i` (its unresolved segments clamped to `pf::REST_MASK`) if there is room below `cap`,
/// the count pass's number; else `bst::OUT` in `st`.
pub(super) fn emit(out: &mut Vec<[u32; 3]>, cap: usize, i: u32, mut p: PathOut, st: &mut u32) {
    p.rest = p.rest.min(pf::REST_MASK);
    if out.len() < cap {
        out.push([i, p.res, p.flags | p.rest]);
    } else {
        *st |= bst::OUT;
    }
}

/// Whether node with `(x, fl)` gets a record (shorthand field patterns and initialisers only; the leaves of `use`
/// trees, not their groups).
#[inline(always)]
fn gets_record_fl(x: u32, fl: u32) -> bool {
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

/// Whether node `i` of kind `x` gets a record.
#[inline(always)]
fn gets_record(a: &Arena<'_>, i: u32, x: u32) -> bool {
    gets_record_fl(x, a.flags(i))
}

/// Walks every record-bearing node inside the patterns of fn `up`'s `PARAMS` child (returning the optional `SELF_PARAM`).
fn walk_fn_params(
    a: &Arena<'_>,
    up: u32,
    o: &mut u32,
    m: &mut Meter,
    mut on_node: impl FnMut(u32, u32, &mut u32, &mut Meter),
) -> u32 {
    if up == NONE || a.kind(up) != kk(k::FN) {
        return NONE;
    }
    let params = find_child(a, up, kk(k::PARAMS), o, m);
    if params == NONE {
        return NONE;
    }
    let pend = params.wrapping_add(a.size(params));
    let self_node = if params + 1 < pend && a.kind(params + 1) == kk(k::SELF_PARAM) { params + 1 } else { NONE };
    super::scope::walk_kids(a, params, o, m, |cur, o, m| {
        if a.kind(cur) != kk(k::PARAM) {
            return false;
        }
        let pat = param_pattern(a, cur, o, m);
        if pat == NONE {
            return false;
        }
        let pe = pat.wrapping_add(a.size(pat));
        let (mut i, mut fq) = (pat, 0u32);
        while i < pe {
            fq += 1;
            if fq > fuel::KIDS {
                *o |= ovf::FUEL;
                break;
            }
            let x = a.kind(i);
            if gets_record(a, i, x) {
                on_node(i, x, o, m);
            }
            i += 1;
        }
        m.note(class::KIDS, fq);
        false
    });
    self_node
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
    let up = owner_node(a, b, o, m);
    walk_fn_params(a, up, o, m, |_, x, _, _| {
        cnt += 1;
        if x == kk(k::PAT_IDENT) || x == kk(k::PAT_FIELD) {
            nloc += 1;
        }
    });
    (cnt, nloc)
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
    let mut locals_buf = vec![[0; 4]; locals_cap];
    body_paths_with(t, a, d0, crates, b, cnt_max, locals_cap, &mut locals_buf, out, m)
}

/// Like [`body_paths`], reusing `locals_buf` across bodies on a worker thread.
pub(crate) fn body_paths_with(
    t: &Tab<'_>,
    a: &Arena<'_>,
    d0: &[[u32; 4]],
    crates: &[[u32; 4]],
    b: u32,
    cnt_max: u32,
    locals_cap: usize,
    locals_buf: &mut Vec<[u32; 4]>,
    out: &mut Vec<[u32; 3]>,
    m: &mut Meter,
) -> u32 {
    let mut nc = NameCache::<NAME_CACHE>::new();
    body_paths_core::<false, NAME_CACHE>(t, a, d0, crates, b, cnt_max, locals_cap, locals_buf, out, m, &mut nc, None, None)
        .expect("two-pass body_paths_core always returns Some")
}

/// Single-pass byte-exact fast path for `resolve_bodies_no_meters`: avoids the preliminary `body_count` walk,
/// reuses a worker-persistent epoch-reset 128-entry [`NameCache`], skips generic-chain walks for non-generic owners,
/// caches per-block glob `use` containers lazily, and consults a worker-persistent 4096-entry module-scope [`ModCache`].
/// Returns `None` on rare edge cases (`size > fuel::WALK`, missing owner def, or fuel overflow) so the caller falls
/// back to exact two-pass `body_count` + `body_paths_with`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn body_paths_single_pass(
    t: &Tab<'_>,
    a: &Arena<'_>,
    d0: &[[u32; 4]],
    crates: &[[u32; 4]],
    b: u32,
    locals_buf: &mut Vec<[u32; 4]>,
    out: &mut Vec<[u32; 3]>,
    nc: &mut NameCache<FAST_NAME_CACHE>,
    mc: &mut ModCache,
) -> Option<u32> {
    let mut bg = BlockGlobs::new();
    body_paths_single_pass_with(t, a, d0, crates, b, locals_buf, out, nc, mc, &mut bg)
}

/// Like [`body_paths_single_pass`], reusing a worker-persistent [`BlockGlobs`] so per-body setup avoids a 320-byte
/// stack memset when `nb == 0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn body_paths_single_pass_with(
    t: &Tab<'_>,
    a: &Arena<'_>,
    d0: &[[u32; 4]],
    crates: &[[u32; 4]],
    b: u32,
    locals_buf: &mut Vec<[u32; 4]>,
    out: &mut Vec<[u32; 3]>,
    nc: &mut NameCache<FAST_NAME_CACHE>,
    mc: &mut ModCache,
    bg: &mut BlockGlobs,
) -> Option<u32> {
    if a.size(b) > fuel::WALK {
        return None;
    }
    nc.reset();
    let mut m = Meter::default();
    body_paths_core::<true, FAST_NAME_CACHE>(t, a, d0, crates, b, 0, 0, locals_buf, out, &mut m, nc, Some(mc), Some(bg))
}

/// Monotonic 128-bit 2-hash bloom filter over local symbol IDs bound so far in a body (`SINGLE = true` fast path).
/// Rejects module/std/enum/fn/const names and fresh `let` bindings in 2 register checks before scanning
/// `locals_buf[..nl]`. Monotonicity guarantees zero false negatives even as inner scopes pop (`nl -= 1`), and
/// guarding by `nl <= fuel::LOCALS as usize` keeps `fuel::LOCALS` overflow semantics 100% bit-exact.
#[derive(Clone, Copy, Default)]
struct LocalBloom(u64, u64);

impl LocalBloom {
    #[inline(always)]
    fn bits(name: u32) -> (u64, u64) {
        let h = name.wrapping_mul(0x9E37_79B9);
        (1u64 << (h & 63), 1u64 << ((h >> 16) & 63))
    }

    #[inline(always)]
    fn insert(&mut self, name: u32) {
        let (b0, b1) = Self::bits(name);
        self.0 |= b0;
        self.1 |= b1;
    }

    #[inline(always)]
    fn may_contain(&self, name: u32) -> bool {
        let (b0, b1) = Self::bits(name);
        (self.0 & b0) != 0 && (self.1 & b1) != 0
    }
}

#[allow(clippy::too_many_arguments)]
fn body_paths_core<const SINGLE: bool, const NC: usize>(
    t: &Tab<'_>,
    a: &Arena<'_>,
    d0: &[[u32; 4]],
    crates: &[[u32; 4]],
    b: u32,
    cnt_max: u32,
    locals_cap: usize,
    locals_buf: &mut Vec<[u32; 4]>,
    out: &mut Vec<[u32; 3]>,
    m: &mut Meter,
    nc: &mut NameCache<NC>,
    mut mc: Option<&mut ModCache>,
    mut bg: Option<&mut BlockGlobs>,
) -> Option<u32> {
    let first_out = out.len();
    let mut o = 0u32;
    let mut st = 0u32;
    let up = owner_node(a, b, &mut o, m);
    let d = if up == NONE { NONE } else { def_of_node0(d0, up, m) };
    let end = b.wrapping_add(a.size(b));
    if d == NONE {
        if SINGLE {
            return None;
        }
        out.resize(first_out + cnt_max as usize, [0; 3]);
        return Some(st | bst::OWNER | status_of(o));
    }
    if SINGLE && (o & ovf::FUEL) != 0 {
        return None;
    }
    let (mm, cr, ed) = def_scope(t, crates, d);
    let d_no_generics = SINGLE && !def_has_generics(a, d0, d, &mut o, m);
    if SINGLE && (o & ovf::FUEL) != 0 {
        return None;
    }
    if !SINGLE && locals_buf.len() < locals_cap {
        locals_buf.resize(locals_cap, [0; 4]);
    }
    let mut nl = 0usize;
    let mut local_bloom = LocalBloom::default();
    macro_rules! add_local {
        ($name:expr, $node:expr, $vf:expr, $se:expr, $now:expr, $o:expr, $m:expr) => {{
            if SINGLE {
                let name = $name;
                local_bloom.insert(name);
                let entry = [name, $node, $vf, $se];
                if nl == locals_buf.len() {
                    locals_buf.push(entry);
                } else {
                    locals_buf[nl] = entry;
                }
                nl += 1;
                true
            } else {
                let mut lc = Locals { l: &mut locals_buf[..locals_cap], nl };
                let ok = lc.add($name, $node, $vf, $se, $now, $o, $m);
                nl = lc.nl;
                ok
            }
        }};
    }
    macro_rules! emit_rec {
        ($i:expr, $p:expr) => {{
            if SINGLE {
                let mut p = $p;
                p.rest = p.rest.min(pf::REST_MASK);
                out.push([$i, p.res, p.flags | p.rest]);
            } else {
                emit(out, first_out + cnt_max as usize, $i, $p, &mut st);
            }
        }};
    }
    // Items and `use`s of the blocks around the owner (a nested fn sees them, not the locals).
    let mut blocks = [(0u32, 0u32); BODY_BLOCKS];
    let mut nb = outer_blocks(a, up, &mut blocks, &mut st, &mut o, m);
    let mut block_end = [0u32; BODY_BLOCKS];
    for bi in 0..nb {
        block_end[bi] = blocks[bi].0.wrapping_add(a.size(blocks[bi].0));
    }
    if SINGLE && let Some(bg) = bg.as_deref_mut() {
        bg.reset_range(nb);
    }
    let mut nested_until = 0u32;
    let mut nested_def = NONE;
    let mut nested_binds = true;

    let mut wd = Words::default();
    // The patterns of the owner fn's parameters: their bindings are visible in the whole body, their paths resolve in
    // the owner's scope.
    let self_node = walk_fn_params(a, up, &mut o, m, |i, x, o, m| {
        let p = if x == kk(k::PAT_IDENT) || x == kk(k::PAT_FIELD) {
            let name = a.payload[i as usize];
            if name != NONE && name != sym::UNDERSCORE {
                if !add_local!(name, i, 0, end, 0, o, m) {
                    st |= bst::LOCALS;
                }
                PathOut { res: res::make(res::LOCAL, i), rest: 0, flags: 0 }
            } else {
                PathOut { res: res::make(res::ERR, 0), rest: 0, flags: pf::UNRESOLVED }
            }
        } else {
            node_words_into::<SINGLE>(t, a, i, x, cr, o, m, &mut wd);
            resolve_words_fast(
                t,
                a,
                d0,
                &wd,
                0,
                nc,
                &blocks[..nb],
                d,
                d,
                mm,
                cr,
                ed,
                o,
                m,
                d_no_generics,
                mc.as_deref_mut(),
                bg.as_deref_mut(),
            )
        };
        emit_rec!(i, p);
    });
    if SINGLE && (o & ovf::FUEL) != 0 {
        out.truncate(first_out);
        return None;
    }

    let mut fw = 0u32;
    let mut i = b + 1;
    while i < end {
        let head = a.head[i as usize];
        let x = head & 0xFFFF;
        if SINGLE {
            // `a.size(b) <= fuel::WALK` is verified by `body_paths_single_pass`, so `fw` can never exceed `fuel::WALK`.
            // Non-interesting nodes neither read nor mutate `nb`/`nl`, so deferring expiration to the next interesting
            // node is exact (and any `fuel::LOCALS` overflow falls back to two-pass `body_paths_with`).
            if !body_walk_interesting(x) {
                i += 1;
                continue;
            }
        } else {
            fw += 1;
            if fw > fuel::WALK {
                o |= ovf::FUEL;
                break;
            }
        }
        let fl = head >> 16;
        if x == kk(k::FN_BODY) || x == kk(k::CONST_INIT) {
            i = i.wrapping_add(a.size(i));
            continue;
        }
        while nb > 0 && i >= block_end[nb - 1] {
            nb -= 1;
        }
        // Locals whose scope ended are never found again: off the top of the slice (fewer steps for every scan).
        let mut f = 0;
        while nl > 0 && locals_buf[nl - 1][3] <= i {
            f += 1;
            if f > fuel::LOCALS {
                o |= ovf::FUEL;
                break;
            }
            nl -= 1;
        }
        if !SINGLE {
            m.note(class::LOCALS, f);
        }
        if starts_nested_item(x) {
            nested_until = nested_until.max(i.wrapping_add(a.size(i)));
            nested_def = def_of_node0(d0, i, m);
            nested_binds = if x == kk(k::FN) { fl & k::F_HAS_BODY != 0 } else { false };
        }
        let nested = i < nested_until;
        let dd = if nested && nested_def != NONE { nested_def } else { d };
        if x == kk(k::E_BLOCK) {
            let bm = block_scope_mask(a, i, &mut o, m);
            if bm != 0 {
                if nb < BODY_BLOCKS {
                    blocks[nb] = (i, bm);
                    block_end[nb] = i.wrapping_add(a.size(i));
                    if SINGLE && let Some(bg) = bg.as_deref_mut() {
                        bg.reset_slot(nb);
                    }
                    nb += 1;
                } else {
                    st |= bst::BLOCKS;
                }
            }
            i += 1;
            continue;
        }
        if !gets_record_fl(x, fl) {
            i += 1;
            continue;
        }

        // A `use` leaf of a block: what it imports (body preparation takes the traits it brings into scope). One in a
        // module declared inside the body would resolve in that module, which this thread does not track.
        if x == kk(k::USE_TREE) {
            let p = if nested {
                PathOut { res: res::make(res::ERR, 0), rest: 0, flags: pf::UNRESOLVED }
            } else {
                use_leaf_res(t, a, d0, i, &blocks[..nb], d, mm, cr, ed, &mut o, m)
            };
            emit_rec!(i, p);
            i += 1;
            continue;
        }

        // In SINGLE mode, shorthand `PAT_FIELD` and `!pbc` `PAT_IDENT` (`mut`/`ref`/`@`) with a non-`_` name when
        // `!nested || nested_binds` unconditionally overwrite `p` with `LOCAL(i)` below, skipping dead module/prelude
        // miss probes (guarded on `nl <= fuel::LOCALS` so fuel overflow still triggers exact fallback).
        let skip_dead_lookup = SINGLE
            && nl <= fuel::LOCALS as usize
            && (x == kk(k::PAT_FIELD)
                || (x == kk(k::PAT_IDENT) && fl & (k::F_PAT_REF | k::F_PAT_MUT | k::F_HAS_SUB) != 0))
            && a.payload[i as usize] != sym::UNDERSCORE
            && (!nested || nested_binds);
        let pbc;
        let mut p;
        if skip_dead_lookup {
            pbc = false;
            p = PathOut { res: res::make(res::LOCAL, i), rest: 0, flags: 0 };
        } else {
            // 1. The segment words; locals for the first segment, then the scopes around (`resolve_words`).
            node_words_into::<SINGLE>(t, a, i, x, cr, &mut o, m, &mut wd);
            pbc = wd.pbc;
            let w0 = if wd.cnt > 0 { wd.sw[0] } else { NONE };
            if x == kk(k::E_PATH) && wd.cnt == 1 && w0 == seg::SELF_MOD && self_node != NONE && !nested {
                p = PathOut { res: res::make(res::LOCAL, self_node), rest: 0, flags: 0 };
            } else {
                let mut first = 0u32;
                if !wd.qself && wd.cnt > 0 && w0 < seg::SPECIAL {
                    let ns0 = if wd.cnt == 1 { wd.ns_last } else { NS_TYPE };
                    if ns0 == NS_VALUE && !nested && !(x == kk(k::PAT_IDENT) && !pbc) {
                        let mut f = 0;
                        if nl > 0 && (!SINGLE || nl > fuel::LOCALS as usize || local_bloom.may_contain(w0)) {
                            let mut r = nl;
                            while r > 0 && first == 0 {
                                f += 1;
                                if f > fuel::LOCALS {
                                    o |= ovf::FUEL;
                                    break;
                                }
                                let l = locals_buf[r - 1];
                                if l[0] == w0 && l[2] <= i && i < l[3] && same_local_ctx(a, l[1], l[2], i) {
                                    first = res::make(res::LOCAL, l[1]);
                                }
                                r -= 1;
                            }
                        }
                        if !SINGLE {
                            m.note(class::LOCALS, f);
                        }
                    }
                }
                if first != 0 && wd.cnt == 1 {
                    // Single-segment local variable hit: `resolve_words_fast` -> `resolve_tail` (`LOCAL != DEF`,
                    // 0 loop iterations) -> `def_site_retry` (`!unresolved`) always returns `LOCAL` verbatim.
                    p = PathOut { res: first, rest: 0, flags: 0 };
                } else {
                    // A nested item in a module declared in the body: that module's scope (`module_scope`).
                    let (nbd, mmd) = match module_scope(t, nested, nested_def, mm) {
                        Some(dm) => (0, dm),
                        None => (nb, mm),
                    };
                    p = resolve_words_fast(
                        t,
                        a,
                        d0,
                        &wd,
                        first,
                        nc,
                        &blocks[..nbd],
                        d,
                        dd,
                        mmd,
                        cr,
                        ed,
                        &mut o,
                        m,
                        d_no_generics && dd == d,
                        mc.as_deref_mut(),
                        bg.as_deref_mut(),
                    );
                    p = def_site_retry(t, a, d0, crates, &wd, i, x, dd, mmd, p, &mut o, m);
                }
            }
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
                // Alternatives of an or-pattern bind the same name once (the same name: with its syntax context, so
                // two `x`s of different macros in one pattern are two bindings).
                let mut dup = false;
                let mut f = 0;
                if nl > 0 && (!SINGLE || nl > fuel::LOCALS as usize || local_bloom.may_contain(name)) {
                    let nc_ctx = name_ctx(a, i);
                    for r in (1..=nl).rev() {
                        f += 1;
                        if f > fuel::LOCALS {
                            o |= ovf::FUEL;
                            break;
                        }
                        let l = locals_buf[r - 1];
                        if l[0] == name && l[2] == vf && l[3] == se && name_ctx(a, l[1]) == nc_ctx {
                            dup = true;
                            p.res = res::make(res::LOCAL, l[1]);
                            break;
                        }
                    }
                }
                if !SINGLE {
                    m.note(class::LOCALS, f);
                }
                if !dup && !add_local!(name, i, vf, se, i, &mut o, m) {
                    st |= bst::LOCALS;
                }
            }
        }
        emit_rec!(i, p);
        i += 1;
    }
    if !SINGLE {
        m.note(class::WALK, fw);
    }
    if SINGLE {
        if (o & ovf::FUEL) != 0 {
            out.truncate(first_out);
            return None;
        }
        return Some(st | status_of(o));
    }
    // The kernel's output slots of records it did not write stay zero.
    out.resize(first_out + cnt_max as usize, [0; 3]);
    Some(st | status_of(o))
}
