// Shared constant-only WGSL helpers for concorde-resolve (no storage bindings).
const LK_ABSENT: u32 = 0u;
const LK_FOUND: u32 = 1u;
const LK_INDET: u32 = 2u;
const LK_WEAK: u32 = 3u;
const LK_DEPTH: u32 = 8u;
const PATH_MAX_SEGS: u32 = 16u;
const CHAIN_MAX: u32 = 16u;
const BODY_BLOCKS: u32 = 16u;
const NAME_CACHE: u32 = 16u;
const LOCAL_MARKS: u32 = 8u;
const BIN_STEPS: u32 = 40u;

struct Look {
    status: u32,
    res: u32,
    vis: u32,
    flags: u32,
}

struct Walk {
    status: u32,
    cont: u32,
    res: u32,
    rest: u32,
    flags: u32,
}

struct PathOut {
    res: u32,
    rest: u32,
    flags: u32,
}

struct Words {
    cnt: u32,
    ns_last: u32,
    qself: u32,
    nt: u32,
    pbc: u32,
}

struct NameCache {
    key: array<vec4<u32>, 16>,
    val: array<vec2<u32>, 16>,
}

struct Scope {
    nb: u32,
    nl: u32,
}

fn kind_of(headv: u32) -> u32 { return headv & 0xFFFFu; }
fn flags_of(headv: u32) -> u32 { return headv >> 16u; }

fn is_item_node(h: u32) -> bool {
    let k = kind_of(h);
    if (k == K_FILE || k == K_MOD || k == K_EXTERN_CRATE || k == K_FN || k == K_STRUCT || k == K_UNION
        || k == K_ENUM || k == K_TRAIT || k == K_IMPL || k == K_TYPE_ALIAS || k == K_CONST || k == K_STATIC
        || k == K_EXTERN_BLOCK || k == K_MACRO_RULES || k == K_MACRO2 || k == K_VARIANT || k == K_FIELD
        || k == K_TYPE_PARAM || k == K_CONST_PARAM) {
        return true;
    }
    if (k == K_USE_TREE) { return (flags_of(h) & A_F_GROUP) == 0u; }
    return false;
}

fn is_path_node(h: u32) -> bool {
    let k = kind_of(h);
    return k == K_TY_PATH || k == K_TRAIT_BOUND;
}

fn is_def_kind(k: u32) -> bool {
    if (k == K_MOD || k == K_EXTERN_CRATE || k == K_FN || k == K_STRUCT || k == K_UNION || k == K_ENUM
        || k == K_TRAIT || k == K_IMPL || k == K_TYPE_ALIAS || k == K_CONST || k == K_STATIC
        || k == K_EXTERN_BLOCK || k == K_MACRO_RULES || k == K_MACRO2 || k == K_VARIANT || k == K_FIELD
        || k == K_TYPE_PARAM || k == K_CONST_PARAM) {
        return true;
    }
    return false;
}

fn def_kind_of(d0w: u32) -> u32 { return d0w & 0xFFu; }
fn def_attrs_of(d0w: u32) -> u32 { return (d0w >> 8u) & 0xFFu; }

fn res_make(cls: u32, payload: u32) -> u32 { return (cls << RES_SHIFT) | payload; }
fn res_class(r: u32) -> u32 { return r >> RES_SHIFT; }
fn res_payload(r: u32) -> u32 { return r & RES_MASK; }

fn look_make(status: u32, res: u32, vis: u32, flags: u32) -> Look {
    return Look(status, res, vis, flags);
}

fn walk_make(status: u32, cont: u32, res: u32, rest: u32, flags: u32) -> Walk {
    return Walk(status, cont, res, rest, flags);
}

fn shl_pair(lo: u32, hi: u32, sh: u32) -> vec2<u32> {
    if (sh == 0u) { return vec2<u32>(lo, hi); }
    if (sh < 32u) { return vec2<u32>(lo << sh, (hi << sh) | (lo >> (32u - sh))); }
    if (sh < 64u) { return vec2<u32>(0u, lo << (sh - 32u)); }
    return vec2<u32>(0u, 0u);
}

fn ent_key(cidx: u32, ns: u32, name: u32, sb: u32) -> vec2<u32> {
    let a = shl_pair(cidx, 0u, sb + 2u);
    let b = shl_pair(ns, 0u, sb);
    return vec2<u32>(a.x | b.x | name, a.y | b.y);
}

fn key_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.y < b.y || (a.y == b.y && a.x < b.x);
}

fn key_eq(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.x == b.x && a.y == b.y;
}

fn key_shr_low(k: vec2<u32>, sh: u32) -> u32 {
    if (sh == 0u) { return k.x; }
    if (sh < 32u) { return (k.x >> sh) | (k.y << (32u - sh)); }
    if (sh < 64u) { return k.y >> (sh - 32u); }
    return 0u;
}

fn part_range(n: u32, part: u32, parts: u32) -> vec2<u32> {
    let k = max(parts, 1u);
    let r = (n + k - 1u) / k;
    let lo = min(part * r, n);
    return vec2<u32>(lo, min(lo + r, n));
}

const IF_DEF: u32 = 1u;
const IF_IMP: u32 = 2u;
const IF_GLOB: u32 = 4u;
const IF_CONT: u32 = 8u;
const IF_CTX_SHIFT: u32 = 4u;
const IF_NENT_SHIFT: u32 = 6u;
const IF_ROOT: u32 = 256u;
const IF_CTOR: u32 = 512u;
