// Semantic attributes kernel (port of shaders/attrs.metal).

//=== ty_attrs
@group(0) @binding(0) var<storage, read> g_head: array<u32>;
@group(0) @binding(1) var<storage, read> g_parent: array<u32>;
@group(0) @binding(2) var<storage, read> g_payload: array<u32>;
@group(0) @binding(3) var<storage, read> g_tok_lo: array<u32>;
@group(0) @binding(4) var<storage, read> g_tok_hi: array<u32>;
@group(0) @binding(5) var<storage, read> g_tkind: array<u32>;
@group(0) @binding(6) var<storage, read> g_wk: array<u32>;
@group(0) @binding(7) var<storage, read_write> g_abits: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> g_lang_tok: array<u32>;
@group(0) @binding(9) var<storage, read> g_n: array<u32>;
@group(0) @binding(30) var<storage, read_write> g_fu: array<atomic<u32>>;

@compute @workgroup_size(256)
fn ty_attrs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= ld_g_n(0)) {
        return;
    }
    let h = ld_g_head(i);
    if (kind_of(h) != K_ATTR || (flags_of(h) & 1u) != 0u) {
        return;
    }
    var fu = ty_fuel_begin(TY_K_ty_attrs, TY_CAP_ty_attrs);
    let sym = ld_g_payload(i);
    let p = ld_g_parent(i);
    if (p == NONE || sym == NONE) {
        return;
    }
    var b = 0u;
    loop {
        if (!(b < N_ATTR)) {
            break;
        }
        if (ld_g_wk(b) == sym) {
            aor_g_abits(p, 1u << b);
            if (b == 0u) {
                var t = ld_g_tok_lo(i);
                let hi = ld_g_tok_hi(i);
                var f = 0u;
                loop {
                    if (!(t < hi)) {
                        break;
                    }
                    if (!fuel_step(&fu, &f, FS_ATTR_TOKS, FB_ATTR_TOKS)) {
                        break;
                    }
                    if (ldb_g_tkind(t) == TOK_LIT_STR) {
                        st_g_lang_tok(p, t);
                        break;
                    }
                    t = t + 1u;
                }
            }
        }
        b = b + 1u;
    }
}
