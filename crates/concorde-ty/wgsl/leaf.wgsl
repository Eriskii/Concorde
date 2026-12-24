// Leaf facts (port of shaders/leaf.metal).

//=== h:leaf
fn abi_code_of(lo: u32, hi: u32) -> u32 {
    let n = hi - lo - 2u;
    var c = 0u;
    loop {
        if (!(c < N_ABI)) {
            break;
        }
        let a = ABI_OFF[c];
        let b = ABI_OFF[c + 1u];
        if (b - a == n) {
            var same = true;
            var i = 0u;
            loop {
                if (!(same && i < n)) {
                    break;
                }
                if (ldb_g_src(lo + 1u + i) != ABI_TEXT[a + i]) {
                    same = false;
                }
                i = i + 1u;
            }
            if (same) {
                return c;
            }
        }
        c = c + 1u;
    }
    return N_ABI;
}

fn digit_value(ch: u32) -> u32 {
    if (ch >= 48u && ch <= 57u) {
        return ch - 48u;
    }
    if (ch >= 97u && ch <= 102u) {
        return 10u + (ch - 97u);
    }
    if (ch >= 65u && ch <= 70u) {
        return 10u + (ch - 65u);
    }
    return 99u;
}

fn neg64(v: vec2<u32>) -> vec2<u32> {
    var borrow = 0u;
    if (v.x != 0u) {
        borrow = 1u;
    }
    return vec2<u32>(0u - v.x, 0u - v.y - borrow);
}

// (lo + hi * 2^32) * base + d, where base <= 16 and d <= 15.
fn mul_small_add(lo: u32, hi: u32, base: u32, d: u32) -> vec2<u32> {
    let x0 = lo & 0xFFFFu;
    let x1 = lo >> 16u;
    let t0 = x0 * base;
    let t1 = x1 * base;
    let low_part = t0 & 0xFFFFu;
    let mid = (t0 >> 16u) + t1;
    let prod_lo = low_part | (mid << 16u);
    let carry = mid >> 16u;
    let new_lo = prod_lo + d;
    var carry2 = 0u;
    if (new_lo < prod_lo) {
        carry2 = 1u;
    }
    let new_hi = hi * base + carry + carry2;
    return vec2<u32>(new_lo, new_hi);
}

// Value of an integer literal token (digits, `_`, base prefix, suffix), as 64 bits (low, high).
fn int_literal(lo_in: u32, hi: u32, fu: ptr<function, TyFuel>) -> vec2<u32> {
    var i = lo_in;
    var base = 10u;
    if (hi - lo_in > 2u && ldb_g_src(lo_in) == 48u) {
        let b = ldb_g_src(lo_in + 1u);
        if (b == 120u) {
            base = 16u;
            i = i + 2u;
        } else if (b == 98u) {
            base = 2u;
            i = i + 2u;
        } else if (b == 111u) {
            base = 8u;
            i = i + 2u;
        }
    }
    var v = vec2<u32>(0u, 0u);
    var f = 0u;
    loop {
        if (!(i < hi)) {
            break;
        }
        if (!fuel_step(fu, &f, FS_LIT_BYTES, FB_LIT_BYTES)) {
            break;
        }
        let ch = ldb_g_src(i);
        i = i + 1u;
        if (ch == 95u) {
            continue;
        }
        let d = digit_value(ch);
        if (d >= base) {
            break;
        }
        v = mul_small_add(v.x, v.y, base, d);
    }
    return v;
}

struct PrimOut {
    ok: bool,
    lo: u32,
    hi: u32,
}

// Value of `<int_prim>::MAX`, `<int_prim>::MIN`, or `<int_prim>::BITS` (if it fits in 64 bits, sign-extended).
fn prim_int_const(ty_sym: u32, lo: u32, hi: u32) -> PrimOut {
    let len = hi - lo;
    var item = 0u;  // 1 = MAX, 2 = MIN, 3 = BITS
    if (len == 3u && ldb_g_src(lo) == 77u && ldb_g_src(lo + 1u) == 65u && ldb_g_src(lo + 2u) == 88u) {
        item = 1u;
    } else if (len == 3u && ldb_g_src(lo) == 77u && ldb_g_src(lo + 1u) == 73u && ldb_g_src(lo + 2u) == 78u) {
        item = 2u;
    } else if (len == 4u && ldb_g_src(lo) == 66u && ldb_g_src(lo + 1u) == 73u && ldb_g_src(lo + 2u) == 84u &&
               ldb_g_src(lo + 3u) == 83u) {
        item = 3u;
    } else {
        return PrimOut(false, 0u, 0u);
    }
    var bits = 0u;
    var sig = false;
    if (ty_sym == SYM_I8) {
        bits = 8u;
        sig = true;
    } else if (ty_sym == SYM_I16) {
        bits = 16u;
        sig = true;
    } else if (ty_sym == SYM_I32) {
        bits = 32u;
        sig = true;
    } else if (ty_sym == SYM_I64 || ty_sym == SYM_ISIZE) {
        bits = 64u;
        sig = true;
    } else if (ty_sym == SYM_I128) {
        bits = 128u;
        sig = true;
    } else if (ty_sym == SYM_U8) {
        bits = 8u;
    } else if (ty_sym == SYM_U16) {
        bits = 16u;
    } else if (ty_sym == SYM_U32) {
        bits = 32u;
    } else if (ty_sym == SYM_U64 || ty_sym == SYM_USIZE) {
        bits = 64u;
    } else if (ty_sym == SYM_U128) {
        bits = 128u;
    } else {
        return PrimOut(false, 0u, 0u);
    }
    if (item == 3u) {
        return PrimOut(true, bits, 0u);
    }
    if (item == 2u) {
        if (!sig) {
            return PrimOut(true, 0u, 0u);
        }
        if (bits > 64u) {
            return PrimOut(false, 0u, 0u);
        }
        let bit = bits - 1u;
        var mag = vec2<u32>(0u, 0u);
        if (bit < 32u) {
            mag.x = 1u << bit;
        } else {
            mag.y = 1u << (bit - 32u);
        }
        let v = neg64(mag);
        return PrimOut(true, v.x, v.y);
    }
    if (bits > 64u) {
        return PrimOut(false, 0u, 0u);
    }
    if (sig) {
        let bit = bits - 1u;
        if (bit < 32u) {
            return PrimOut(true, (1u << bit) - 1u, 0u);
        }
        return PrimOut(true, 0xFFFFFFFFu, (1u << (bit - 32u)) - 1u);
    }
    if (bits == 64u) {
        return PrimOut(true, 0xFFFFFFFFu, 0xFFFFFFFFu);
    }
    if (bits < 32u) {
        return PrimOut(true, (1u << bits) - 1u, 0u);
    }
    if (bits == 32u) {
        return PrimOut(true, 0xFFFFFFFFu, 0u);
    }
    return PrimOut(true, 0xFFFFFFFFu, (1u << (bits - 32u)) - 1u);
}

struct Prim128 {
    ok: bool,
    v: vec4<u32>,
}

// 128-bit `<u128|i128>::{MAX, MIN}` values that do not fit in 64 bits.
fn prim_int_const_128(ty_sym: u32, lo: u32, hi: u32, neg: bool) -> Prim128 {
    var res = Prim128(false, vec4<u32>(0u, 0u, 0u, 0u));
    if (ty_sym != SYM_U128 && ty_sym != SYM_I128) {
        return res;
    }
    let len = hi - lo;
    let is_max = len == 3u && ldb_g_src(lo) == 77u && ldb_g_src(lo + 1u) == 65u && ldb_g_src(lo + 2u) == 88u;
    let is_min = len == 3u && ldb_g_src(lo) == 77u && ldb_g_src(lo + 1u) == 73u && ldb_g_src(lo + 2u) == 78u;
    if (ty_sym == SYM_U128 && is_max && !neg) {
        res.ok = true;
        res.v = vec4<u32>(5u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
        return res;
    }
    if (ty_sym == SYM_I128 && is_max) {
        res.ok = true;
        if (neg) {
            res.v = vec4<u32>(5u, 1u, 0u, 0x80000000u);
        } else {
            res.v = vec4<u32>(5u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0x7FFFFFFFu);
        }
        return res;
    }
    if (ty_sym == SYM_I128 && is_min && !neg) {
        res.ok = true;
        res.v = vec4<u32>(5u, 0u, 0u, 0x80000000u);
        return res;
    }
    return res;
}

fn const_leaf(lo_in: u32, hi_in: u32, fu: ptr<function, TyFuel>) -> vec4<u32> {
    var lo = lo_in;
    var hi = hi_in;
    // Strip one pair of braces: `{ N }`, `{ usize::MAX }`.
    if (hi - lo >= 2u && ldb_g_tkind(lo) == 17u && ldb_g_tkind(hi - 1u) == 18u) {
        lo = lo + 1u;
        hi = hi - 1u;
    }
    var neg = false;
    if (hi > lo && ldb_g_tkind(lo) == TOK_PUNCT && ld_g_taux(lo) == 45u) {
        neg = true;
        lo = lo + 1u;
    }
    if (hi - lo == 1u) {
        let k = ldb_g_tkind(lo);
        if (k == TOK_LIT_INT) {
            var v = int_literal(ld_g_tlo_b(lo), ld_g_thi_b(lo), fu);
            if (neg) {
                v = neg64(v);
            }
            return vec4<u32>(1u, v.x, v.y, 0u);
        }
        if (!neg && k == TOK_LIT_CHAR) {
            let a = ld_g_tlo_b(lo);
            let b = ld_g_thi_b(lo);
            if (b - a == 3u && ldb_g_src(a) == 39u && ldb_g_src(a + 2u) == 39u && ldb_g_src(a + 1u) != 92u &&
                ldb_g_src(a + 1u) < 0x80u) {
                return vec4<u32>(1u, ldb_g_src(a + 1u), 0u, 0u);
            }
            if (b - a == 4u && ldb_g_src(a) == 39u && ldb_g_src(a + 1u) == 92u && ldb_g_src(a + 3u) == 39u) {
                let e = ldb_g_src(a + 2u);
                var ch = NONE;
                if (e == 48u) {
                    ch = 0u;
                } else if (e == 110u) {
                    ch = 10u;
                } else if (e == 114u) {
                    ch = 13u;
                } else if (e == 116u) {
                    ch = 9u;
                } else if (e == 92u) {
                    ch = 92u;
                } else if (e == 39u) {
                    ch = 39u;
                } else if (e == 34u) {
                    ch = 34u;
                }
                if (ch != NONE) {
                    return vec4<u32>(1u, ch, 0u, 0u);
                }
            }
        }
        if (!neg && k == TOK_IDENT) {
            let s = ld_g_taux(lo);
            if (s == SYM_TRUE) {
                return vec4<u32>(4u, 1u, 0u, 0u);
            }
            if (s == SYM_FALSE) {
                return vec4<u32>(4u, 0u, 0u, 0u);
            }
            return vec4<u32>(2u, s, 0u, 0u);
        }
    }
    // `<int_prim>::MAX`, `<int_prim>::MIN`, `<int_prim>::BITS` (also `<<int_prim>>::...`).
    var ty_tok = NONE;
    var item_tok = NONE;
    if (hi - lo == 4u && ldb_g_tkind(lo) == TOK_IDENT && ldb_g_tkind(lo + 1u) == TOK_PUNCT && ld_g_taux(lo + 1u) == 58u &&
        ldb_g_tkind(lo + 2u) == TOK_PUNCT && ld_g_taux(lo + 2u) == 58u && ldb_g_tkind(lo + 3u) == TOK_IDENT) {
        ty_tok = lo;
        item_tok = lo + 3u;
    } else if (hi - lo == 6u && ldb_g_tkind(lo) == TOK_PUNCT && ld_g_taux(lo) == 60u &&
               ldb_g_tkind(lo + 1u) == TOK_IDENT && ldb_g_tkind(lo + 2u) == TOK_PUNCT && ld_g_taux(lo + 2u) == 62u &&
               ldb_g_tkind(lo + 3u) == TOK_PUNCT && ld_g_taux(lo + 3u) == 58u && ldb_g_tkind(lo + 4u) == TOK_PUNCT &&
               ld_g_taux(lo + 4u) == 58u && ldb_g_tkind(lo + 5u) == TOK_IDENT) {
        ty_tok = lo + 1u;
        item_tok = lo + 5u;
    }
    if (ty_tok != NONE) {
        let sym = ld_g_taux(ty_tok);
        let ilo = ld_g_tlo_b(item_tok);
        let ihi = ld_g_thi_b(item_tok);
        let out = prim_int_const(sym, ilo, ihi);
        if (out.ok) {
            var v = vec2<u32>(out.lo, out.hi);
            if (neg) {
                v = neg64(v);
            }
            return vec4<u32>(1u, v.x, v.y, 0u);
        }
        let out128 = prim_int_const_128(sym, ilo, ihi, neg);
        if (out128.ok) {
            return out128.v;
        }
    }
    return vec4<u32>(3u, 0u, 0u, 0u);
}

// Header word of a signature from the FN item (`holder`, is_item) or the fn pointer type itself.
fn sig_header(holder: u32, is_item: bool, fu: ptr<function, TyFuel>) -> u32 {
    let fl = flags_of(ld_g_head(holder));
    var hdr = 0u;
    var abi = 0u;
    var unsafe_ = (fl & A_F_UNSAFE) != 0u;
    var abi_node = NONE;
    if ((fl & A_F_EXTERN) != 0u) {
        abi_node = find_child(holder, K_ABI, fu);
        abi = 1u;
    }
    if (is_item) {
        let il = ld_g_parent(holder);
        var eb = NONE;
        if (il != NONE) {
            eb = ld_g_parent(il);
        }
        if (eb != NONE && kind_of(ld_g_head(eb)) == K_EXTERN_BLOCK) {
            unsafe_ = (fl & A_F_SAFE) == 0u;
            abi = 1u;
            abi_node = find_child(eb, K_ABI, fu);
        }
    }
    if (abi_node != NONE && ld_g_payload(abi_node) != NONE) {
        let t = ld_g_payload(abi_node);
        abi = abi_code_of(ld_g_tlo_b(t), ld_g_thi_b(t));
    }
    if (unsafe_) {
        hdr = hdr | FNH_UNSAFE;
    }
    return hdr | (abi << FNH_ABI_SHIFT);
}

//=== ty_leaf_info
@group(0) @binding(0) var<storage, read> g_wrec: array<u32>;  // vec4
@group(0) @binding(1) var<storage, read> g_head: array<u32>;
@group(0) @binding(2) var<storage, read> g_parent: array<u32>;
@group(0) @binding(3) var<storage, read> g_size: array<u32>;
@group(0) @binding(4) var<storage, read> g_payload: array<u32>;
@group(0) @binding(5) var<storage, read> g_tok_lo: array<u32>;
@group(0) @binding(6) var<storage, read> g_tok_hi: array<u32>;
@group(0) @binding(7) var<storage, read> g_tkind: array<u32>;
@group(0) @binding(8) var<storage, read> g_taux: array<u32>;
@group(0) @binding(9) var<storage, read> g_tlo_b: array<u32>;
@group(0) @binding(10) var<storage, read> g_thi_b: array<u32>;
@group(0) @binding(11) var<storage, read> g_src: array<u32>;
@group(0) @binding(12) var<storage, read_write> g_wleaf: array<u32>;  // vec4
@group(0) @binding(13) var<storage, read> g_n: array<u32>;
@group(0) @binding(14) var<storage, read> g_abits: array<u32>;
@group(0) @binding(30) var<storage, read_write> g_fu: array<atomic<u32>>;

@compute @workgroup_size(256)
fn ty_leaf_info(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = gid.x;
    if (w >= ld_g_n(0)) {
        return;
    }
    let r = ld4_g_wrec(w);
    if (r.w != OP_ARRAY_LEN && r.w != OP_CONST_ARG && r.w != OP_FN_PTR && r.w != OP_SIG) {
        return;
    }
    var fu = ty_fuel_begin(TY_K_ty_leaf_info, TY_CAP_ty_leaf_info);
    let node = r.x;
    var leaf = vec4<u32>(0u, 0u, 0u, 0u);
    if (r.w == OP_ARRAY_LEN || r.w == OP_CONST_ARG) {
        leaf = const_leaf(ld_g_tok_lo(node), ld_g_tok_hi(node), &fu);
    } else if (r.w == OP_FN_PTR) {
        leaf.x = sig_header(node, false, &fu);
        if ((flags_of(ld_g_head(node)) & A_F_VARIADIC) != 0u) {
            leaf.x = leaf.x | FNH_VARIADIC;
        }
    } else if (r.w == OP_SIG) {
        let f = ld_g_parent(node);
        leaf.x = sig_header(f, true, &fu);
        if ((ld_g_abits(f) & (1u << ATTR_TARGET_FEATURE)) != 0u) {
            leaf.x = leaf.x | FNH_UNSAFE;
        }
        if ((flags_of(ld_g_head(f)) & A_F_ASYNC) != 0u) {
            leaf.y = 1u;
        }
        var c = node + 1u;
        let end = node + ld_g_size(node);
        var fc = 0u;
        loop {
            if (!(c < end)) {
                break;
            }
            if (!fuel_step(&fu, &fc, FS_SIG_VARIADIC, FB_SIG_VARIADIC)) {
                break;
            }
            if (kind_of(ld_g_head(c)) == K_PARAM && (flags_of(ld_g_head(c)) & A_F_VARIADIC) != 0u) {
                leaf.x = leaf.x | FNH_VARIADIC;
            }
            c = c + ld_g_size(c);
        }
    }
    st4_g_wleaf(w, leaf);
}
