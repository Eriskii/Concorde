// Binder signatures (port of shaders/binder.metal).

//=== h:binder
const BND_DEFAULT: u32 = 0xFFFFFFFEu;
const BND_SLOT_CAP: u32 = 64u;
const BPK_OTHER: u32 = 0u;
const BPK_ADT: u32 = 1u;
const BPK_ALIAS: u32 = 2u;
const BPK_TRAIT: u32 = 3u;
const KEY_NONE: u32 = 0u;
const KEY_NAMED: u32 = 1u;
const KEY_FRESH: u32 = 2u;
const KEY_STATIC: u32 = 3u;
const KEY_FREE: u32 = 4u;
const KEY_ERR: u32 = 5u;

struct Bx {
    root: u32,
    sym_static: u32,
    sym_anon: u32,
}

struct Pk {
    kind: u32,
    lts: u32,
    nargs: u32,
    au: u32,
}

struct ObjOf {
    obj: u32,
    nargs: u32,
}

fn bx_kind(n: u32) -> u32 {
    return kind_of(ld_g_head(n));
}

fn bx_flags(n: u32) -> u32 {
    return flags_of(ld_g_head(n));
}

fn bx_is_ty(k: u32) -> bool {
    return k >= K_TY_PATH && k <= K_TY_TYPEOF;
}

fn bx_is_scope(x: Bx, n: u32) -> bool {
    let k = bx_kind(n);
    if (k == K_TY_FN) {
        return true;
    }
    return k == K_PATH_SEG && (bx_flags(n) & A_F_PAREN_ARGS) != 0u;
}

fn bx_key(kind: u32, a: u32, b: u32) -> vec3<u32> {
    return vec3<u32>(kind, a, b);
}

fn bx_key_eq(x: vec3<u32>, y: vec3<u32>) -> bool {
    return x.x == y.x && x.y == y.y && x.z == y.z;
}

fn bx_lifetimes(x: Bx, item: u32, fu: ptr<function, TyFuel>) -> u32 {
    var c = item + 1u;
    let end = item + ld_g_size(item);
    var fc = 0u;
    loop {
        if (!(c < end)) {
            break;
        }
        if (!fuel_step(fu, &fc, FS_BND_GEN, FB_BND_GEN)) {
            break;
        }
        if (bx_kind(c) == K_GENERICS) {
            var y = c + 1u;
            let yend = c + ld_g_size(c);
            var n = 0u;
            var fy = 0u;
            loop {
                if (!(y < yend)) {
                    break;
                }
                if (!fuel_step(fu, &fy, FS_BND_GEN, FB_BND_GEN)) {
                    break;
                }
                if (bx_kind(y) == K_LIFETIME_PARAM) {
                    n = n + 1u;
                }
                y = y + ld_g_size(y);
            }
            return n;
        }
        c = c + ld_g_size(c);
    }
    return 0u;
}

fn bx_named(x: Bx, n: u32, fu: ptr<function, TyFuel>) -> Pk {
    var r = Pk(BPK_OTHER, 0u, 0u, 0u);
    let p = ld_g_ppos(n);
    if (p == NONE) {
        return r;
    }
    let f = ld_g_pflags(p);
    let rv = ld_g_pres(p);
    if ((f & (PF_REST_MASK | PF_UNRESOLVED | PF_QSELF)) != 0u || res_class(rv) != RC_DEF) {
        return r;
    }
    let d = ld4_g_d0(res_payload(rv));
    let item = d.x;
    let dk = d.y & 0xFFu;
    if (dk == DK_STRUCT || dk == DK_ENUM || dk == DK_UNION) {
        r.kind = BPK_ADT;
    } else if (dk == DK_TY_ALIAS) {
        r.kind = BPK_ALIAS;
    } else if (dk == DK_TRAIT) {
        r.kind = BPK_TRAIT;
        let gx = ld4_g_ginfo(item).x;
        if (gx > 0u) {
            r.nargs = gx - 1u;
        } else {
            r.nargs = 0u;
        }
        if ((flags_of(ld_g_head(item)) & A_F_AUTO) != 0u) {
            r.au = 1u;
        }
    } else {
        return r;
    }
    r.lts = bx_lifetimes(x, item, fu);
    return r;
}

fn bx_path(x: Bx, n: u32, fu: ptr<function, TyFuel>) -> Pk {
    if ((bx_flags(n) & A_F_QSELF) != 0u) {
        return Pk(BPK_OTHER, 0u, 0u, 0u);
    }
    return bx_named(x, n, fu);
}

fn bx_bound(x: Bx, n: u32, fu: ptr<function, TyFuel>) -> Pk {
    var o = bx_named(x, n, fu);
    if (o.kind != BPK_TRAIT) {
        o.kind = BPK_OTHER;
    }
    return o;
}

// `ArenaSyntax::binding_rank`: the binding items are the aux words of the object's W node's kids.
fn bx_rank(x: Bx, obj: u32, term: u32, fu: ptr<function, TyFuel>) -> u32 {
    let w = ld_g_wpos(obj);
    if (w == NONE) {
        return 0u;
    }
    let wr = ld4_g_wrec(w);
    let kid0 = wr.y;
    let nk = wr.z;
    var item = NONE;
    var f = 0u;
    var i = 0u;
    loop {
        if (!(i < nk)) {
            break;
        }
        if (!fuel_step(fu, &f, FS_BND_RANK, FB_BND_RANK)) {
            break;
        }
        let ax = ld_g_wkaux(kid0 + i);
        let kd = ax >> 28u;
        if (kd == 2u || kd == 3u) {
            let kwn = w + ld_g_wkids(kid0 + i);
            if (ld4_g_wrec(kwn).x == term) {
                item = ax & 0x07FFFFFFu;
            }
        }
        i = i + 1u;
    }
    var rank = 0u;
    f = 0u;
    i = 0u;
    loop {
        if (!(i < nk)) {
            break;
        }
        if (!fuel_step(fu, &f, FS_BND_RANK, FB_BND_RANK)) {
            break;
        }
        let ax = ld_g_wkaux(kid0 + i);
        let kd = ax >> 28u;
        if ((kd == 2u || kd == 3u) && (ax & 0x07FFFFFFu) < item) {
            rank = rank + 1u;
        }
        i = i + 1u;
    }
    return rank;
}

// `Walk::index_of` with the predicate "a type" (`types_only`) or "a type or a const argument".
fn bx_index_of(x: Bx, p: u32, c: u32, types_only: bool, fu: ptr<function, TyFuel>) -> u32 {
    var y = p + 1u;
    let end = p + ld_g_size(p);
    var i = 0u;
    var f = 0u;
    loop {
        if (!(y < end)) {
            break;
        }
        if (!fuel_step(fu, &f, FS_BND_KIDS, FB_BND_KIDS)) {
            break;
        }
        let k = bx_kind(y);
        var ok = bx_is_ty(k);
        if (!types_only && k == K_CONST_ARG) {
            ok = true;
        }
        if (y == c) {
            if (ok) {
                return i;
            }
            return NONE;
        }
        if (ok) {
            i = i + 1u;
        }
        y = y + ld_g_size(y);
    }
    return NONE;
}

fn bx_last_child(x: Bx, p: u32, kind: u32, fu: ptr<function, TyFuel>) -> u32 {
    var y = p + 1u;
    let end = p + ld_g_size(p);
    var last = NONE;
    var f = 0u;
    loop {
        if (!(y < end)) {
            break;
        }
        if (!fuel_step(fu, &f, FS_BND_KIDS, FB_BND_KIDS)) {
            break;
        }
        let k = bx_kind(y);
        if (kind == NONE) {
            if (bx_is_ty(k)) {
                last = y;
            }
        } else if (k == kind) {
            last = y;
        }
        y = y + ld_g_size(y);
    }
    return last;
}

fn bx_nth_lifetime(x: Bx, seg: u32, i: u32, fu: ptr<function, TyFuel>) -> u32 {
    if (seg == NONE) {
        return NONE;
    }
    var y = seg + 1u;
    let end = seg + ld_g_size(seg);
    var j = 0u;
    var f = 0u;
    loop {
        if (!(y < end)) {
            break;
        }
        if (!fuel_step(fu, &f, FS_BND_KIDS, FB_BND_KIDS)) {
            break;
        }
        if (bx_kind(y) == K_LIFETIME) {
            if (j == i) {
                return y;
            }
            j = j + 1u;
        }
        y = y + ld_g_size(y);
    }
    return NONE;
}

// The principal bound of a `TY_DYN` (`Walk::principal`); `pk` gets what it names.
fn bx_principal(x: Bx, d: u32, pk: ptr<function, Pk>, fu: ptr<function, TyFuel>) -> u32 {
    var y = d + 1u;
    let end = d + ld_g_size(d);
    var f = 0u;
    loop {
        if (!(y < end)) {
            break;
        }
        if (!fuel_step(fu, &f, FS_BND_KIDS, FB_BND_KIDS)) {
            break;
        }
        if (bx_kind(y) == K_TRAIT_BOUND && (bx_flags(y) & A_F_MAYBE) == 0u) {
            let b = bx_bound(x, y, fu);
            if (b.kind == BPK_TRAIT && b.au == 0u) {
                *pk = b;
                return y;
            }
        }
        y = y + ld_g_size(y);
    }
    (*pk).kind = BPK_OTHER;
    (*pk).lts = 0u;
    (*pk).nargs = 0u;
    (*pk).au = 0u;
    return NONE;
}

// `Walk::find_param`: the `LIFETIME_PARAM` a lifetime named `sym` at `from` refers to (NONE: none), and its holder.
fn bx_find_param(x: Bx, sym: u32, from_n: u32, holder: ptr<function, u32>, fu: ptr<function, TyFuel>) -> u32 {
    var a = from_n;
    var fu_ = 0u;
    loop {
        if (!fuel_step(fu, &fu_, FS_BND_UP, FB_BND_UP)) {
            break;
        }
        let ka = bx_kind(a);
        if (ka == K_TY_FN || ka == K_TRAIT_BOUND) {
            let b = a + 1u;
            if (b < a + ld_g_size(a) && bx_kind(b) == K_BINDER) {
                var y = b + 1u;
                let end = b + ld_g_size(b);
                var f = 0u;
                loop {
                    if (!(y < end)) {
                        break;
                    }
                    if (!fuel_step(fu, &f, FS_BND_KIDS, FB_BND_KIDS)) {
                        break;
                    }
                    if (bx_kind(y) == K_LIFETIME_PARAM && ld_g_payload(y) == sym) {
                        *holder = a;
                        return y;
                    }
                    y = y + ld_g_size(y);
                }
            }
        }
        if (a == x.root) {
            break;
        }
        a = ld_g_parent(a);
    }
    *holder = NONE;
    return NONE;
}

fn bx_owner_is_root(x: Bx, h: u32) -> bool {
    if (h == x.root) {
        return true;
    }
    if (h == NONE) {
        return false;
    }
    return bx_kind(h) == K_TRAIT_BOUND && ld_g_parent(h) == x.root;
}

fn bx_scope_is_root(x: Bx, s: u32) -> bool {
    if (s == x.root) {
        return true;
    }
    if (bx_kind(s) != K_PATH_SEG) {
        return false;
    }
    let q = ld_g_parent(s);
    if (q == x.root) {
        return true;
    }
    return q != NONE && bx_kind(q) == K_TRAIT_BOUND && ld_g_parent(q) == x.root;
}

fn bx_named_ident(x: Bx, lt: u32, fu: ptr<function, TyFuel>) -> vec3<u32> {
    let sym = ld_g_payload(lt);
    if (sym == x.sym_static) {
        return bx_key(KEY_STATIC, 0u, 0u);
    }
    var h = 0u;
    let lp = bx_find_param(x, sym, lt, &h, fu);
    if (lp == NONE) {
        return bx_key(KEY_FREE, sym, 0u);
    }
    return bx_key(KEY_NAMED, lp, 0u);
}

fn bx_elided(x: Bx, lt: u32) -> bool {
    return lt == NONE || ld_g_payload(lt) == x.sym_anon;
}

fn bx_fresh(n: u32, slot: u32) -> vec3<u32> {
    return bx_key(KEY_FRESH, n, slot & 0xFFFFu);
}

fn bx_root_named(x: Bx, id: vec3<u32>) -> vec3<u32> {
    if (id.x != KEY_NAMED) {
        return bx_key(KEY_NONE, 0u, 0u);
    }
    let lp = id.y;
    let pp = ld_g_parent(lp);
    var h = NONE;
    if (pp != NONE) {
        h = ld_g_parent(pp);
    }
    if (bx_owner_is_root(x, h)) {
        return id;
    }
    return bx_key(KEY_NONE, 0u, 0u);
}

fn bx_ident(x: Bx, n: u32, slot: u32, lt: u32, fu: ptr<function, TyFuel>) -> vec3<u32> {
    if (bx_elided(x, lt)) {
        return bx_fresh(n, slot);
    }
    return bx_named_ident(x, lt, fu);
}

fn bx_ref_lifetime(x: Bx, r: u32) -> u32 {
    let c = r + 1u;
    if (c < r + ld_g_size(r) && bx_kind(c) == K_LIFETIME) {
        return c;
    }
    return NONE;
}

fn bx_add(id: vec3<u32>, d0: ptr<function, vec3<u32>>, nd: ptr<function, u32>) {
    if ((*nd) == 0u) {
        *d0 = id;
        *nd = 1u;
    } else if (!bx_key_eq(id, *d0)) {
        *nd = 2u;
    }
}

fn bx_elide_seg_lts(
    x: Bx, m: u32, holder: u32, lts: u32, d0: ptr<function, vec3<u32>>, nd: ptr<function, u32>,
    fu: ptr<function, TyFuel>
) {
    let n = min(lts, BND_SLOT_CAP);
    if (n == 0u) {
        return;
    }
    let seg = bx_last_child(x, holder, K_PATH_SEG, fu);
    var i = 0u;
    loop {
        if (!(i < n)) {
            break;
        }
        let lt = bx_nth_lifetime(x, seg, i, fu);
        let id = bx_ident(x, m, i, lt, fu);
        bx_add(id, d0, nd);
        i = i + 1u;
    }
}

// `Walk::elision`.
fn bx_elision(x: Bx, scope: u32, fu: ptr<function, TyFuel>) -> vec3<u32> {
    var ret = NONE;
    if ((bx_flags(scope) & A_F_HAS_RET) != 0u) {
        ret = bx_last_child(x, scope, NONE, fu);
    }
    var found = bx_key(KEY_NONE, 0u, 0u);
    var nparams = 0u;
    var c = scope + 1u;
    let end = scope + ld_g_size(scope);
    var fc = 0u;
    loop {
        if (!(c < end)) {
            break;
        }
        if (!fuel_step(fu, &fc, FS_BND_KIDS, FB_BND_KIDS)) {
            break;
        }
        if (c != ret && bx_is_ty(bx_kind(c))) {
            var d0 = bx_key(KEY_NONE, 0u, 0u);
            var nd = 0u;
            var m = c;
            let mend = c + ld_g_size(c);
            var fm = 0u;
            loop {
                if (!(m < mend)) {
                    break;
                }
                if (!fuel_step(fu, &fm, FS_BND_ELIDE, FB_BND_ELIDE)) {
                    break;
                }
                if (bx_is_scope(x, m)) {
                    m = m + ld_g_size(m);
                    continue;
                }
                let km = bx_kind(m);
                if (km == K_TY_REF) {
                    let lt = bx_ref_lifetime(x, m);
                    let id = bx_ident(x, m, 0u, lt, fu);
                    bx_add(id, &d0, &nd);
                } else if (km == K_TY_PATH) {
                    let pk = bx_path(x, m, fu);
                    if (pk.kind != BPK_OTHER) {
                        bx_elide_seg_lts(x, m, m, pk.lts, &d0, &nd, fu);
                    }
                } else if (km == K_TY_DYN) {
                    var pk: Pk;
                    let tb = bx_principal(x, m, &pk, fu);
                    if (pk.kind == BPK_TRAIT) {
                        bx_elide_seg_lts(x, m, tb, pk.lts, &d0, &nd, fu);
                    }
                    let lb = bx_last_child(x, m, K_LIFETIME_BOUND, fu);
                    if (lb != NONE) {
                        let id = bx_ident(x, m, 0xFFFFu, lb, fu);
                        bx_add(id, &d0, &nd);
                    }
                }
                m = m + 1u;
            }
            if (nd > 0u) {
                nparams = nparams + 1u;
                if (nparams == 1u && nd == 1u) {
                    found = d0;
                } else {
                    found = bx_key(KEY_ERR, 0u, 0u);
                }
            }
        }
        c = c + ld_g_size(c);
    }
    if (nparams == 1u && found.x != KEY_ERR) {
        return found;
    }
    return bx_key(KEY_NONE, 0u, 0u);
}

// `Walk::elided_key`.
fn bx_elided_key(x: Bx, n: u32, slot: u32, fu: ptr<function, TyFuel>) -> vec3<u32> {
    var cur = n;
    var scope = NONE;
    var f = 0u;
    loop {
        if (!fuel_step(fu, &f, FS_BND_UP, FB_BND_UP)) {
            break;
        }
        if (cur == x.root) {
            return bx_key(KEY_NONE, 0u, 0u);
        }
        let p = ld_g_parent(cur);
        if (bx_is_scope(x, p)) {
            scope = p;
            break;
        }
        cur = p;
    }
    if (scope == NONE || !bx_scope_is_root(x, scope)) {
        return bx_key(KEY_NONE, 0u, 0u);
    }
    var out = false;
    if ((bx_flags(scope) & A_F_HAS_RET) != 0u && cur == bx_last_child(x, scope, NONE, fu)) {
        out = true;
    }
    if (!out) {
        return bx_fresh(n, slot);
    }
    let e = bx_elision(x, scope, fu);
    if (e.x == KEY_FRESH) {
        return e;
    }
    return bx_root_named(x, e);
}

// `Walk::region_key` for a lifetime written as `lt` (not `BND_DEFAULT`).
fn bx_written_key(x: Bx, n: u32, slot: u32, lt: u32, fu: ptr<function, TyFuel>) -> vec3<u32> {
    if (!bx_elided(x, lt)) {
        return bx_root_named(x, bx_named_ident(x, lt, fu));
    }
    return bx_elided_key(x, n, slot, fu);
}

// `Walk::region_key`.
fn bx_region_key(x: Bx, n: u32, slot: u32, lt: u32, fu: ptr<function, TyFuel>) -> vec3<u32> {
    if (lt != BND_DEFAULT) {
        return bx_written_key(x, n, slot, lt, fu);
    }
    if (n == x.root) {
        return bx_key(KEY_NONE, 0u, 0u);
    }
    var p = ld_g_parent(n);
    var f = 0u;
    loop {
        if (p == x.root) {
            break;
        }
        if (bx_kind(p) != K_TY_PAREN) {
            break;
        }
        if (!fuel_step(fu, &f, FS_BND_UP, FB_BND_UP)) {
            break;
        }
        p = ld_g_parent(p);
    }
    if (bx_kind(p) != K_TY_REF) {
        return bx_key(KEY_NONE, 0u, 0u);
    }
    return bx_written_key(x, p, 0u, bx_ref_lifetime(x, p), fu);
}

// `Walk::object_of`: the trait object of a segment's parent `q` (NONE: none) and its argument count.
fn bx_object_of(x: Bx, q: u32, fu: ptr<function, TyFuel>) -> ObjOf {
    var r = ObjOf(NONE, 0u);
    let kq = bx_kind(q);
    if (kq == K_TY_PATH) {
        let pk = bx_path(x, q, fu);
        if (pk.kind != BPK_TRAIT) {
            return r;
        }
        r.obj = q;
        r.nargs = pk.nargs;
        return r;
    }
    if (kq == K_TRAIT_BOUND) {
        let d = ld_g_parent(q);
        if (d == NONE || bx_kind(d) != K_TY_DYN) {
            return r;
        }
        let pk = bx_bound(x, q, fu);
        if (pk.kind != BPK_TRAIT || pk.au != 0u) {
            return r;
        }
        r.obj = d;
        r.nargs = pk.nargs;
        return r;
    }
    return r;
}

struct PathRes {
    ok: bool,
    len: u32,
    over: u32,
    steps: array<u32, 12>,
}

// `Walk::path_of`: the steps from the root to `n` (root first), their count in `len`; false when the path is not
// recorded. `over` is set when it is too long.
fn bx_path_of(x: Bx, n: u32, fu: ptr<function, TyFuel>) -> PathRes {
    var res: PathRes;
    res.ok = false;
    res.len = 0u;
    res.over = 0u;
    var rev: array<u32, 12>;
    var nr = 0u;
    var cur = n;
    var f = 0u;
    loop {
        if (cur == x.root) {
            break;
        }
        if (!fuel_step(fu, &f, FS_BND_UP, FB_BND_UP)) {
            break;
        }
        let p = ld_g_parent(cur);
        if (p == NONE) {
            return res;
        }
        let kp = bx_kind(p);
        var s0 = NONE;
        var s1 = NONE;
        if (kp == K_TY_PAREN || kp == K_TRAIT_BOUND || kp == K_TY_DYN) {
        } else if (kp == K_TY_REF || kp == K_TY_PTR || kp == K_TY_SLICE || kp == K_TY_ARRAY) {
            s0 = 0u;
        } else if (kp == K_TY_TUPLE || kp == K_TY_FN) {
            s0 = bx_index_of(x, p, cur, true, fu);
            if (s0 == NONE) {
                return res;
            }
        } else if (kp == K_TY_PATH) {
            if (bx_kind(cur) != K_PATH_SEG || cur != bx_last_child(x, p, K_PATH_SEG, fu)) {
                return res;
            }
            let pk = bx_path(x, p, fu);
            if (pk.kind != BPK_ADT && pk.kind != BPK_TRAIT) {
                return res;
            }
        } else if (kp == K_PATH_SEG) {
            let q = ld_g_parent(p);
            if (p != bx_last_child(x, q, K_PATH_SEG, fu)) {
                return res;
            }
            if ((bx_flags(p) & A_F_PAREN_ARGS) != 0u) {
                let ob = bx_object_of(x, q, fu);
                if (ob.obj == NONE) {
                    return res;
                }
                if ((bx_flags(p) & A_F_HAS_RET) != 0u && cur == bx_last_child(x, p, NONE, fu)) {
                    s0 = 1u + bx_rank(x, ob.obj, cur, fu);
                } else {
                    s0 = bx_index_of(x, p, cur, true, fu);
                    if (s0 == NONE) {
                        return res;
                    }
                    s1 = 0u;
                }
            } else if (bx_kind(cur) != K_ASSOC_BINDING) {
                s0 = bx_index_of(x, p, cur, false, fu);
                if (s0 == NONE) {
                    return res;
                }
            }
        } else if (kp == K_ASSOC_BINDING) {
            if ((bx_flags(p) & (A_F_ASSOC_BOUND | A_F_HAS_ARGS)) != 0u) {
                return res;
            }
            let seg = ld_g_parent(p);
            let ob = bx_object_of(x, ld_g_parent(seg), fu);
            if (ob.obj == NONE) {
                return res;
            }
            s0 = ob.nargs + bx_rank(x, ob.obj, cur, fu);
        } else {
            return res;
        }
        if (s0 != NONE) {
            rev[nr] = s0;
            nr = nr + 1u;
        }
        if (s1 != NONE) {
            rev[nr] = s1;
            nr = nr + 1u;
        }
        if (nr > BND_MAX_S) {
            res.over = 1u;
            return res;
        }
        cur = p;
    }
    var i = 0u;
    loop {
        if (!(i < nr)) {
            break;
        }
        res.steps[i] = rev[nr - 1u - i];
        i = i + 1u;
    }
    res.len = nr;
    res.ok = true;
    return res;
}

// One holder's entries (`signature`'s `ents`), at most `BND_MAX_E` of at most `BND_MAX_S` steps.
struct BxEnts {
    steps: array<u32, 120>,  // BND_MAX_E * BND_MAX_S
    n: array<u32, 12>,
    key: array<vec3<u32>, 12>,
    count: u32,
    over: u32,
}

// `signature`'s `pos`: one region position.
fn bx_pos(
    x: Bx, e: ptr<function, BxEnts>, n: u32, slot: u32, lt: u32, fu: ptr<function, TyFuel>
) {
    let key = bx_region_key(x, n, slot, lt, fu);
    if (key.x == KEY_NONE) {
        return;
    }
    let pr = bx_path_of(x, n, fu);
    if (!pr.ok) {
        if (pr.over != 0u) {
            (*e).over = 1u;
        }
        return;
    }
    if (pr.len >= BND_MAX_S || (*e).count == BND_MAX_E) {
        (*e).over = 1u;
        return;
    }
    let i = (*e).count;
    (*e).count = (*e).count + 1u;
    var j = 0u;
    loop {
        if (!(j < pr.len)) {
            break;
        }
        (*e).steps[i * BND_MAX_S + j] = pr.steps[j];
        j = j + 1u;
    }
    (*e).steps[i * BND_MAX_S + pr.len] = BND_R | slot;
    (*e).n[i] = pr.len + 1u;
    (*e).key[i] = key;
}

// `steps` of entry a < entry b (lexicographic, a prefix first).
fn bx_less(e: ptr<function, BxEnts>, a: u32, b: u32) -> bool {
    let na = (*e).n[a];
    let nb = (*e).n[b];
    var j = 0u;
    loop {
        if (!(j < na && j < nb)) {
            break;
        }
        let sa = (*e).steps[a * BND_MAX_S + j];
        let sb = (*e).steps[b * BND_MAX_S + j];
        if (sa != sb) {
            return sa < sb;
        }
        j = j + 1u;
    }
    return na < nb;
}

fn bx_pos_seg_lts(
    x: Bx, e: ptr<function, BxEnts>, n: u32, holder: u32, lts: u32, fu: ptr<function, TyFuel>
) {
    let m = min(lts, BND_SLOT_CAP);
    if (m == 0u) {
        return;
    }
    let seg = bx_last_child(x, holder, K_PATH_SEG, fu);
    var i = 0u;
    loop {
        if (!(i < m)) {
            break;
        }
        let lt = bx_nth_lifetime(x, seg, i, fu);
        bx_pos(x, e, n, i, lt, fu);
        i = i + 1u;
    }
}

// The holder's entries (`signature`): the scan of its subtree.
fn bx_collect(x: Bx, e: ptr<function, BxEnts>, fu: ptr<function, TyFuel>) {
    (*e).count = 0u;
    (*e).over = 0u;
    let root = x.root;
    let end = root + ld_g_size(root);
    var n = root;
    var f = 0u;
    loop {
        if (!(n < end)) {
            break;
        }
        if (!fuel_step(fu, &f, FS_BND_SCAN, FB_BND_SCAN)) {
            break;
        }
        let k = bx_kind(n);
        if (k == K_TY_REF) {
            bx_pos(x, e, n, 0u, bx_ref_lifetime(x, n), fu);
        } else if (k == K_TY_PATH) {
            let pk = bx_path(x, n, fu);
            if (pk.kind == BPK_ADT || pk.kind == BPK_TRAIT) {
                bx_pos_seg_lts(x, e, n, n, pk.lts, fu);
                if (pk.kind == BPK_TRAIT) {
                    bx_pos(x, e, n, 0xFFFFu, BND_DEFAULT, fu);
                }
            }
        } else if (k == K_TY_DYN) {
            var pk: Pk;
            let tb = bx_principal(x, n, &pk, fu);
            if (pk.kind == BPK_TRAIT) {
                bx_pos_seg_lts(x, e, n, tb, pk.lts, fu);
            }
            let lb = bx_last_child(x, n, K_LIFETIME_BOUND, fu);
            var lt = BND_DEFAULT;
            if (lb != NONE) {
                lt = lb;
            }
            bx_pos(x, e, n, 0xFFFFu, lt, fu);
        }
        n = n + 1u;
    }
}

fn bx_words(e: ptr<function, BxEnts>) -> u32 {
    if ((*e).over != 0u) {
        return 1u;
    }
    var q = 0u;
    var i = 0u;
    loop {
        if (!(i < (*e).count)) {
            break;
        }
        q = q + 1u + (*e).n[i];
        i = i + 1u;
    }
    return q;
}

// Writes the list's words into `bsc + off` (sorted by steps, variables numbered by first occurrence).
fn bx_encode(e: ptr<function, BxEnts>, off: u32) {
    if ((*e).over != 0u) {
        st_g_bsc(off, BND_OVERFLOW);
        return;
    }
    var ord: array<u32, 12>;
    var i = 0u;
    loop {
        if (!(i < (*e).count)) {
            break;
        }
        ord[i] = i;
        i = i + 1u;
    }
    i = 1u;
    loop {
        if (!(i < (*e).count)) {
            break;
        }
        let v = ord[i];
        var j = i;
        loop {
            if (!(j > 0u && bx_less(e, v, ord[j - 1u]))) {
                break;
            }
            ord[j] = ord[j - 1u];
            j = j - 1u;
        }
        ord[j] = v;
        i = i + 1u;
    }
    var keys: array<vec3<u32>, 12>;
    var nk = 0u;
    var q = 0u;
    var t = 0u;
    loop {
        if (!(t < (*e).count)) {
            break;
        }
        let ii = ord[t];
        var var_ = nk;
        var j = 0u;
        loop {
            if (!(j < nk)) {
                break;
            }
            if (bx_key_eq(keys[j], (*e).key[ii])) {
                var_ = j;
                break;
            }
            j = j + 1u;
        }
        if (var_ == nk) {
            keys[nk] = (*e).key[ii];
            nk = nk + 1u;
        }
        st_g_bsc(off + q, ((*e).n[ii] << 8u) | var_);
        q = q + 1u;
        var k = 0u;
        loop {
            if (!(k < (*e).n[ii])) {
                break;
            }
            st_g_bsc(off + q, (*e).steps[ii * BND_MAX_S + k]);
            q = q + 1u;
            k = k + 1u;
        }
        t = t + 1u;
    }
}

//=== ty_binder
@group(0) @binding(0) var<storage, read> g_head: array<u32>;
@group(0) @binding(1) var<storage, read> g_parent: array<u32>;
@group(0) @binding(2) var<storage, read> g_size: array<u32>;
@group(0) @binding(3) var<storage, read> g_payload: array<u32>;
@group(0) @binding(4) var<storage, read> g_ppos: array<u32>;
@group(0) @binding(5) var<storage, read> g_pres: array<u32>;
@group(0) @binding(6) var<storage, read> g_pflags: array<u32>;
@group(0) @binding(7) var<storage, read> g_d0: array<u32>;  // vec4
@group(0) @binding(8) var<storage, read> g_ginfo: array<u32>;  // vec4
@group(0) @binding(9) var<storage, read> g_wpos: array<u32>;
@group(0) @binding(10) var<storage, read> g_wrec: array<u32>;  // vec4
@group(0) @binding(11) var<storage, read> g_winfo: array<u32>;  // vec4
@group(0) @binding(12) var<storage, read> g_wkids: array<u32>;
@group(0) @binding(13) var<storage, read> g_wkaux: array<u32>;
@group(0) @binding(14) var<storage, read_write> g_boff: array<u32>;
@group(0) @binding(15) var<storage, read_write> g_bsc: array<u32>;
@group(0) @binding(16) var<storage, read_write> g_lreq: array<u32>;  // vec2
@group(0) @binding(17) var<storage, read_write> g_status: array<atomic<u32>>;
@group(0) @binding(18) var<storage, read> g_bp: array<u32>;
@group(0) @binding(19) var<storage, read> g_nw: array<u32>;
@group(0) @binding(30) var<storage, read_write> g_fu: array<atomic<u32>>;

@compute @workgroup_size(256)
fn ty_binder(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = gid.x;
    if (w >= ld_g_nw(0)) {
        return;
    }
    let r = ld4_g_wrec(w);
    let info = ld4_g_winfo(w);
    let holder = r.w == OP_FN_PTR || r.w == OP_DYN || (r.w == OP_PATH && info.z == 8u);
    let mode = ld_g_bp(0);
    if (mode == 0u) {
        st_g_boff(w, 0u);
    } else {
        st2_g_lreq(w, vec2<u32>(0u, NO_REQ));
    }
    if (!holder) {
        return;
    }
    var fu = ty_fuel_begin(TY_K_ty_binder, TY_CAP_ty_binder);
    let x = Bx(r.x, ld_g_bp(2), ld_g_bp(3));
    var e: BxEnts;
    bx_collect(x, &e, &fu);
    let n = bx_words(&e);
    if (mode == 0u) {
        st_g_boff(w, n);
        return;
    }
    if (n == 0u) {
        return;
    }
    let off = ld_g_boff(w);
    if (off + n > ld_g_bp(1)) {
        aor_g_status(0u, 1024u);
        return;
    }
    bx_encode(&e, off);
    st2_g_lreq(w, vec2<u32>(off, n));
}

//=== ty_binder_fin
@group(0) @binding(0) var<storage, read> g_lreq: array<u32>;  // vec2
@group(0) @binding(1) var<storage, read> g_lres: array<u32>;
@group(0) @binding(2) var<storage, read_write> g_wleaf: array<u32>;  // vec4
@group(0) @binding(3) var<storage, read> g_nw: array<u32>;

@compute @workgroup_size(256)
fn ty_binder_fin(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = gid.x;
    if (w >= ld_g_nw(0)) {
        return;
    }
    let lr = ld2_g_lreq(w);
    if (lr.y != NO_REQ) {
        let leaf = ld4_g_wleaf(w);
        st4_g_wleaf(w, vec4<u32>(leaf.x, leaf.y, leaf.z, ld_g_lres(w)));
    }
}
