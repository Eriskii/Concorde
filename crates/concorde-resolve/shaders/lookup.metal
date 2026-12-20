// Name lookup over the sorted entry table, with glob traversal (explicit names shadow globs), and the walk over
// the segments of a path. Shared by the import fixpoint and the path kernels.
//
// Determinacy. Imports resolve in rounds that read each other's results, so a lookup has four outcomes:
// FOUND, ABSENT (determined: nothing there and nothing can appear), INDET (an unresolved single import with this
// very name is in the way) and WEAK (nothing found, but an unresolved glob of the container might still add the
// name). A lookup never acts on INDET or WEAK as if it were an answer, so the fixpoint is the same whatever the
// order the threads ran in. Globs that are not accessible from the asker do not count; the import being resolved
// never blocks itself (`ignore`).

#define LK_ABSENT 0u
#define LK_FOUND 1u
#define LK_INDET 2u
#define LK_WEAK 3u
#define LK_DEPTH 8

struct Tab {
    device const uint4* d1;
    device const uint4* cinfo;
    device const ulong* ekey;
    device atomic_uint* eval;
    device atomic_uint* evis;     // visibility of the binding; imports clip it when they resolve
    device const uint2* seg;      // per container: entry range
    device const uint4* glob0;    // per glob: (importer, vis, import index, 0)
    device atomic_uint* gtarget;  // per glob: 0 pending, container + 1, NONE failed
    device const uint2* gseg;     // per container: glob range
    device atomic_uint* cprelude; // per crate: 0 pending, container + 1, NONE none
    device const uint*  croot;
    device const uint*  croot_def;
    device const ulong* ext_key;
    device const uint*  ext_val;
    device const uint*  wk;
    device const uint4* dyn_ext;  // extern crate items of crate roots: (crate, name, target crate, 0)
    device atomic_uint* status;   // the resolution's status words (ST_DYN_EXT: the number of dyn_ext rows; ST_FUEL)
    uint sb;
    uint n_ext;
    uint dyn_cap;                 // rows of dyn_ext
};

// Extern prelude lookup: the dependencies given by the host, then the `extern crate` items of crate roots (the table's
// rows, `Params::dyn_cap`; a step of fuel per 32 rows past the first 32).
__attribute__((always_inline)) inline uint ext_find(thread const Tab& t, uint crate, uint name, thread RFuel& ovf) {
    uint r = ext_lookup(t.ext_key, t.ext_val, t.n_ext, crate, name, ovf);
    if (r != NONE) return r;
    uint n = load_u32(&t.status[ST_DYN_EXT]);
    for (uint i = 0; i < n && i < t.dyn_cap; i++) {
        if (i != 0u && (i & 31u) == 0u && !rtake(ovf, false)) break;
        uint4 row = t.dyn_ext[i];
        if (row.x == crate && row.y == name) return row.z;
    }
    return NONE;
}

struct Look { uint status; uint res; uint vis; uint flags; };

inline Look look_make(uint status, uint res, uint vis, uint flags) {
    Look l; l.status = status; l.res = res; l.vis = vis; l.flags = flags; return l;
}

// A lookup's answer and the thread's fuel after it: what the out-of-line lookups return (`common.metal`).
struct LookF { Look l; RFuel f; };

inline LookF lookf(Look l, RFuel f) {
    LookF r; r.l = l; r.f = f; return r;
}

// First entry of (container c, ns, name), or NONE.
__attribute__((always_inline)) inline uint find_entry(thread const Tab& t, uint c, uint ns, uint name, thread RFuel& ovf) {
    uint2 s = t.seg[c];
    ulong key = ent_key(c, ns, name, t.sb);
    uint lo = s.x, hi = s.y;
    for (uint f = 0u; f < BIN_STEPS && lo < hi; f++) {
        if (!rtake(ovf, false)) break;
        uint mid = (lo + hi) >> 1;
        if (t.ekey[mid] < key) lo = mid + 1u; else hi = mid;
    }
    return (lo < s.y && t.ekey[lo] == key) ? lo : NONE;
}

// Looks `name` up in container c0: explicit entries first, then the globs (recursively). `ovf` gets OVF_DEPTH if the
// glob chain is deeper than the explicit stack, OVF_FUEL (and the answer is INDET) if the lookup runs out of fuel.
__attribute__((noinline)) LookF look_in_ool(
    thread const Tab& t, uint c0, uint ns, uint name, uint ignore_gp, uint3 own, uint from0, RFuel ovf
) {
    uint fc[LK_DEPTH], fg[LK_DEPTH], fvia[LK_DEPTH], ares[LK_DEPTH], avis[LK_DEPTH], ast[LK_DEPTH];
    uint sp = 0;
    fc[0] = c0; fg[0] = NONE; fvia[0] = NONE; ares[0] = 0u; avis[0] = 0u; ast[0] = 0u;
    bool have = false;
    Look ret = look_make(LK_ABSENT, 0u, 0u, 0u);
    uint f = 0u;
    while (true) {
        if (!rtake(ovf, ++f > FUEL_LOOK)) return lookf(look_make(LK_INDET, 0u, 0u, 0u), ovf);
        uint c = fc[sp];
        uint fromlvl = (sp == 0u) ? from0 : fc[sp - 1u];
        if (!have) {
            if (fg[sp] == NONE) {
                fg[sp] = t.gseg[c].x;
                uint e = find_entry(t, c, ns, name, ovf);
                if (e != NONE) {
                    // All entries of this key (duplicates are rare). An accessible resolved one wins, then any resolved
                    // one (privacy is checked by the caller), and an unresolved one the asker could see blocks.
                    ulong key = ent_key(c, ns, name, t.sb);
                    uint end = t.seg[c].y;
                    bool pend = false;
                    Look any = look_make(LK_ABSENT, 0u, 0u, 0u);
                    for (uint j = e; j < end && t.ekey[j] == key; j++) {
                        if (!rtake(ovf, ++f > FUEL_LOOK)) return lookf(look_make(LK_INDET, 0u, 0u, 0u), ovf);
                        if (j == own.x || j == own.y || j == own.z) continue;
                        uint v = load_u32(&t.eval[j]);
                        bool acc = vis_accessible(t.cinfo, load_u32(&t.evis[j]), fromlvl, ovf);
                        if (v == 0u) {
                            if (acc) pend = true;
                        } else if (v != ABSENT) {
                            if (acc && !have) { ret = look_make(LK_FOUND, v, load_u32(&t.evis[j]), 0u); have = true; }
                            else if (any.status == LK_ABSENT) any = look_make(LK_FOUND, v, load_u32(&t.evis[j]), 0u);
                        }
                    }
                    if (!have && pend) return lookf(look_make(LK_INDET, 0u, 0u, 0u), ovf);
                    if (!have && any.status == LK_FOUND) { ret = any; have = true; }
                }
            }
            if (!have) {
                uint hi = t.gseg[c].y;
                bool pushed = false;
                while (fg[sp] < hi) {
                    if (!rtake(ovf, ++f > FUEL_LOOK)) return lookf(look_make(LK_INDET, 0u, 0u, 0u), ovf);
                    uint gp = fg[sp];
                    fg[sp] = gp + 1u;
                    if (gp == ignore_gp) continue;
                    uint4 g = t.glob0[gp];
                    if (!vis_accessible(t.cinfo, g.y, fromlvl, ovf)) continue;
                    uint tg = load_u32(&t.gtarget[gp]);
                    if (tg == 0u) { ast[sp] |= 2u; continue; }
                    if (tg == NONE) continue;
                    uint T = tg - 1u;
                    bool cyc = false;
                    for (uint i = 0; i <= sp; i++) if (fc[i] == T) cyc = true;   // at most LK_DEPTH
                    if (cyc) continue;
                    if (sp + 1u >= LK_DEPTH) { ovf.bits |= OVF_DEPTH; continue; }
                    sp++;
                    fc[sp] = T; fg[sp] = NONE; fvia[sp] = gp; ares[sp] = 0u; avis[sp] = 0u; ast[sp] = 0u;
                    pushed = true;
                    break;
                }
                if (pushed) continue;
                if ((ast[sp] & 1u) != 0u) ret = look_make(LK_FOUND, ares[sp], avis[sp], (ast[sp] & 4u) != 0u ? 1u : 0u);
                else if ((ast[sp] & 2u) != 0u) ret = look_make(LK_WEAK, 0u, 0u, 0u);
                else ret = look_make(LK_ABSENT, 0u, 0u, 0u);
            }
        }
        if (sp == 0u) return lookf(ret, ovf);
        uint gp = fvia[sp];
        sp--;
        have = false;
        if (ret.status == LK_INDET) return lookf(ret, ovf);
        if (ret.status == LK_WEAK) {
            ast[sp] |= 2u;
        } else if (ret.status == LK_FOUND && vis_accessible(t.cinfo, ret.vis, fc[sp], ovf)) {
            uint v = vis_min(t.cinfo, ret.vis, t.glob0[gp].y, ovf);
            if ((ast[sp] & 1u) == 0u) { ast[sp] |= 1u; ares[sp] = ret.res; avis[sp] = v; }
            else if (ares[sp] != ret.res) ast[sp] |= 4u;
            else if (vis_ge(t.cinfo, v, avis[sp], ovf)) avis[sp] = v;
            if ((ret.flags & 1u) != 0u) ast[sp] |= 4u;
        }
    }
}

// `look_in_ool` with the thread's fuel in and out.
__attribute__((always_inline)) inline Look look_in(
    thread const Tab& t, uint c0, uint ns, uint name, uint ignore_gp, uint3 own, uint from0, thread RFuel& ovf
) {
    LookF r = look_in_ool(t, c0, ns, name, ignore_gp, own, from0, ovf);
    ovf = r.f;
    return r.l;
}

// The primitive type named `name`, as a Res, or 0.
inline uint prim_of(thread const Tab& t, uint name) {
    if (name == NONE) return 0u;
    for (uint i = 0; i < 19u; i++) if (t.wk[WK_PRIM0 + i] == name) return res_make(RC_PRIM, i);
    return 0u;
}

// Lexical lookup of the first segment of a path in module scope `m` of crate `cr`: the module's own names (with
// globs), the extern prelude, the std prelude and the primitive types, in this order. `weak_ok`: an unresolved
// glob does not stop the search (import paths; see the determinacy note).
__attribute__((noinline)) LookF lex_lookup_ool(
    thread const Tab& t, uint m, uint cr, uint ns, uint name, uint ignore_gp, uint3 own, RFuel ovf
) {
    Look r = look_in(t, m, ns, name, ignore_gp, own, m, ovf);
    if (r.status == LK_FOUND || r.status == LK_INDET) return lookf(r, ovf);
    bool weak = (r.status == LK_WEAK);
    if (ns == NS_TYPE) {
        uint c2 = ext_find(t, cr, name, ovf);
        if (c2 != NONE) return lookf(look_make(LK_FOUND, res_make(RC_DEF, t.croot_def[c2]), PUBLIC, 0u), ovf);
    }
    uint pre = load_u32(&t.cprelude[cr]);
    if (pre == 0u) return lookf(look_make(LK_INDET, 0u, 0u, 0u), ovf);
    if (pre != NONE) {
        Look p = look_in(t, pre - 1u, ns, name, ignore_gp, own, m, ovf);
        if (p.status == LK_FOUND && vis_accessible(t.cinfo, p.vis, m, ovf)) return lookf(p, ovf);
        if (p.status == LK_INDET || p.status == LK_WEAK) return lookf(look_make(LK_INDET, 0u, 0u, 0u), ovf);
    }
    if (ns == NS_TYPE) {
        uint pr = prim_of(t, name);
        if (pr != 0u) return lookf(look_make(LK_FOUND, pr, PUBLIC, 0u), ovf);
    }
    return lookf(weak ? look_make(LK_WEAK, 0u, 0u, 0u) : look_make(LK_ABSENT, 0u, 0u, 0u), ovf);
}

// `lex_lookup_ool` with the thread's fuel in and out.
__attribute__((always_inline)) inline Look lex_lookup(
    thread const Tab& t, uint m, uint cr, uint ns, uint name, uint ignore_gp, uint3 own, thread RFuel& ovf
) {
    LookF r = lex_lookup_ool(t, m, cr, ns, name, ignore_gp, own, ovf);
    ovf = r.f;
    return r.l;
}

// Result of walking the first `plen` segments of a path.
#define PW_OK 0u
#define PW_INDET 1u
#define PW_FAIL 2u
struct Walk { uint status; uint cont; uint res; uint rest; uint flags; };

inline Walk walk_make(uint status, uint cont, uint res, uint rest, uint flags) {
    Walk w; w.status = status; w.cont = cont; w.res = res; w.rest = rest; w.flags = flags; return w;
}

// Walks segments segw[off .. off + plen) as module-like prefixes. `m` is the scope module of the path, `cr` its
// crate, `is2015` marks root-relative import paths. Returns the container the prefix leads to (NONE when the
// prefix is empty). Out of fuel: PW_INDET.
__attribute__((always_inline)) inline Walk walk_prefix(
    thread const Tab& t, device const uint* segw, uint off, uint plen, uint m, uint cr, bool is2015, uint ignore_gp,
    uint3 own, thread RFuel& ovf
) {
    uint cur = NONE;
    bool ext_only = false;
    bool roots = true;       // still at the start: `self` and `super` may chain
    for (uint i = 0; i < plen; i++) {
        if (!rtake(ovf, i >= FUEL_SEGS)) return walk_make(PW_INDET, NONE, 0u, 0u, 0u);
        uint w = segw[off + i];
        if (roots) {
            if (i == 0u && w == SEG_ROOT) {
                if (is2015) cur = t.croot[cr]; else ext_only = true;
                roots = false;
                continue;
            }
            if (i == 0u && w == SEG_CRATE) { cur = t.croot[cr]; roots = false; continue; }
            if (i == 0u && (w & 0xFF000000u) == SEG_DOLLAR) { cur = t.croot[w & 0xFFFFFFu]; roots = false; continue; }
            if (i == 0u && w == SEG_SELF_MOD) { cur = m; continue; }
            if (w == SEG_SUPER && (i == 0u || cur != NONE)) {
                uint base = (cur == NONE) ? m : cur;
                uint p = t.cinfo[base].y;
                if (p == NONE) return walk_make(PW_FAIL, NONE, 0u, 0u, 0u);
                cur = p;
                continue;
            }
        }
        roots = false;
        if (w >= SEG_SPECIAL) return walk_make(PW_FAIL, NONE, 0u, 0u, 0u);
        Look r;
        if (cur == NONE) {
            if (ext_only) {
                uint c2 = ext_find(t, cr, w, ovf);
                r = (c2 == NONE) ? look_make(LK_ABSENT, 0u, 0u, 0u)
                                 : look_make(LK_FOUND, res_make(RC_DEF, t.croot_def[c2]), PUBLIC, 0u);
            } else if (is2015) {
                r = look_in(t, t.croot[cr], NS_TYPE, w, ignore_gp, own, t.croot[cr], ovf);
                if (r.status == LK_ABSENT) {
                    uint c2 = ext_find(t, cr, w, ovf);
                    if (c2 != NONE) r = look_make(LK_FOUND, res_make(RC_DEF, t.croot_def[c2]), PUBLIC, 0u);
                }
            } else {
                r = lex_lookup(t, m, cr, NS_TYPE, w, ignore_gp, own, ovf);
            }
        } else {
            r = look_in(t, cur, NS_TYPE, w, ignore_gp, own, m, ovf);
            if (r.status == LK_FOUND && !vis_accessible(t.cinfo, r.vis, m, ovf)) r = look_make(LK_ABSENT, 0u, 0u, 0u);
        }
        if (r.status == LK_INDET || r.status == LK_WEAK) return walk_make(PW_INDET, NONE, 0u, 0u, 0u);
        if (r.status == LK_ABSENT) return walk_make(PW_FAIL, NONE, 0u, 0u, 0u);
        if (res_class(r.res) != RC_DEF) return walk_make(PW_FAIL, NONE, r.res, plen - i - 1u, 0u);
        uint cc = t.d1[res_payload(r.res)].y;
        if (cc == NONE) return walk_make(PW_FAIL, NONE, r.res, plen - i - 1u, 0u);
        cur = cc;
        ext_only = false;
    }
    return walk_make(PW_OK, cur, 0u, 0u, 0u);
}

#define TAB_PARAMS \
    device const uint4* d1        [[buffer(0)]],  \
    device const uint4* cinfo     [[buffer(1)]],  \
    device const ulong* ekey      [[buffer(2)]],  \
    device atomic_uint* eval      [[buffer(3)]],  \
    device atomic_uint* evis      [[buffer(4)]],  \
    device const uint2* seg       [[buffer(5)]],  \
    device const uint4* glob0     [[buffer(6)]],  \
    device atomic_uint* gtarget   [[buffer(7)]],  \
    device const uint2* gseg      [[buffer(8)]],  \
    device atomic_uint* cprelude  [[buffer(9)]],  \
    device const uint*  croot     [[buffer(10)]], \
    device const uint*  croot_def [[buffer(11)]], \
    device const ulong* ext_key   [[buffer(12)]], \
    device const uint*  ext_val   [[buffer(13)]], \
    device const uint*  wk        [[buffer(14)]], \
    device const uint4* dyn_ext   [[buffer(15)]], \
    device atomic_uint* tstatus   [[buffer(16)]]

#define MAKE_TAB(P) { d1, cinfo, ekey, eval, evis, seg, glob0, gtarget, gseg, cprelude, croot, croot_def, ext_key, \
                      ext_val, wk, dyn_ext, tstatus, P.sym_bits, P.n_ext, P.dyn_cap }

