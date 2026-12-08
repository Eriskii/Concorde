// Track 3D: GPU-Parallel Polonius-Style Datalog Borrow Checker (Metal Compute Shaders).
//
// Assumes `common.metal` is prepended (providing `<metal_stdlib>`, `Token`, `TOK_*`, `ERR_*`,
// `fnv1a_combine`).
//
// Architecture (100% parallel across all functions on Apple Metal GPU):
//   - Stage B0 (`bck_brace_depth_deltas`, `bck_mark_items`, `bck_scatter_u32`,
//               `bck_register_noncopy_types`, `bck_extract_fn_spans`):
//       Parallel discovery of non-Copy structs/enums, explicit `#[derive(Copy)]` types,
//       `impl` method receiver modes (`&self` / `&mut self` / `self`), ref-returning functions,
//       and top-level / `impl` function spans `(start_tok, body_tok, end_tok)`.
//   - Pass B1 (`bck_extract_facts`):
//       1 GPU thread per function constructs a compact per-function CFG (`edges[256]`) and
//       Polonius Datalog base fact table (`BckFnFacts`: up to 128 program points, 48 variables
//       as 64-bit bitmasks, 32 active loans as 32-bit bitmasks, 64 origin subset edges).
//   - Pass B2 (`bck_solve_polonius`):
//       1 GPU thread per function solves the Polonius Datalog fixed-point equations in parallel
//       using single-instruction 64-bit/32-bit bitwise joins:
//         1. Origin subset closure:      `origin_loans[to] |= origin_loans[from]`
//         2. Backward NLL liveness:      `live_in[p] = use[p] | (live_out[p] & ~def[p])`
//         3. Forward loan propagation:   `loan_live_in[to] |= loan_live_out[from] & active_origins[to]`
//         4. Forward move-state flow:    `moved_out[p] = ((moved_in[p] & ~reinit[p]) | moved[p]) & noncopy`
//         5. Error rule evaluation:      `ERR_USE_AFTER_MOVE`, `ERR_BORROW_CONFLICT`, `ERR_DANGLING_REF`
//
// Apple M5 AGX Safety Rules strictly enforced throughout:
//   - Never pass nullptr as a `device T*` pointer.
//   - Never write backwards-decrementing loops indexing `buf[k - 1u]` with `k--`.
//   - Zero recursion (strictly iterative stacks & bounded loops).
//   - Large multi-call helpers marked `__attribute__((noinline)) static`.
//   - Zero `switch` statements and zero `uchar` types.
//   - All symbols namespaced with `bck_` / `BCK_` / `Bck` for collision-free linking.

#ifdef __METAL_VERSION__
#define BCK_BUF(n) [[buffer(n)]]
#define BCK_GID    [[thread_position_in_grid]]
#else
#define BCK_BUF(n)
#define BCK_GID
#endif

// --- Limits & Constants (mirrors src/borrowck.rs 1:1) ---

constant uint BCK_MAX_POINTS     = 128u;
constant uint BCK_MAX_VARS       = 48u;
constant uint BCK_MAX_LOANS      = 32u;
constant uint BCK_MAX_EDGES      = 256u;
constant uint BCK_MAX_SUBSETS    = 64u;
constant uint BCK_MAX_CTRL_DEPTH = 24u;
constant uint BCK_MAX_CALL_DEPTH = 16u;

constant uint BCK_INVALID_U32    = 0xFFFFFFFFu;
constant uint BCK_NO_VAR         = 0xFFu;
constant uint BCK_NO_PT          = 0xFFu;

// BckFnSpan / BckFnFacts fn_flags bits
constant uint BCK_FN_RETURNS_REF = (1u << 0);
constant uint BCK_FN_IS_METHOD   = (1u << 1);
constant uint BCK_FN_SKIPPED     = (1u << 2);

// pt_ret_info flags (bits 0..7 hold returned ref var_id or BCK_NO_VAR)
constant uint BCK_RET_VAR_MASK           = 0xFFu;
constant uint BCK_RET_DIRECT_LOCAL_REF   = (1u << 8);
constant uint BCK_RET_IMMEDIATE_CONFLICT = (1u << 9);
constant uint BCK_RET_IMMEDIATE_DANGLING = (1u << 10);
constant uint BCK_RET_IMMEDIATE_UAM      = (1u << 11);

// Type flag bits returned by bck_parse_type_flags
constant uint BCK_TY_IS_REF     = (1u << 0);
constant uint BCK_TY_IS_MUT_REF = (1u << 1);
constant uint BCK_TY_IS_MOVE    = (1u << 2);

// Method receiver kinds stored in method_sym_kinds
constant uint BCK_RECV_NONE     = 0u;
constant uint BCK_RECV_REF      = 1u; // &self
constant uint BCK_RECV_MUT_REF  = 2u; // &mut self
constant uint BCK_RECV_VALUE    = 3u; // self

// Function return classification stored in fn_ret_kinds
constant uint BCK_FNRET_NONE    = 0u;
constant uint BCK_FNRET_REF     = 1u; // returns &T / &mut T
constant uint BCK_FNRET_MOVE    = 2u; // returns non-Copy aggregate (struct/enum/Vec/Box/String)

// Iterative control-flow frame kinds
constant uint BCK_CTRL_FN        = 0u;
constant uint BCK_CTRL_BLOCK     = 1u;
constant uint BCK_CTRL_IF_THEN   = 2u;
constant uint BCK_CTRL_IF_ELSE   = 3u;
constant uint BCK_CTRL_LOOP      = 4u;
constant uint BCK_CTRL_MATCH     = 5u;
constant uint BCK_CTRL_MATCH_ARM = 6u;

// Verified FNV-1a 32-bit identifier hashes (verified against fnv1a_32 in src/borrowck.rs)
constant uint BCK_HASH_VEC       = 0xd5bae885u;
constant uint BCK_HASH_BOX       = 0xd5cb7ed2u;
constant uint BCK_HASH_STRING    = 0x604f4858u;
constant uint BCK_HASH_HASHMAP   = 0x10ed206du;
constant uint BCK_HASH_HASHSET   = 0xfb4fda57u;
constant uint BCK_HASH_BTREEMAP  = 0x558add41u;
constant uint BCK_HASH_BTREESET  = 0x9f375cf3u;
constant uint BCK_HASH_COPY      = 0x658f3664u;
constant uint BCK_HASH_DERIVE    = 0x66b5c436u;
constant uint BCK_HASH_SELF      = 0x645ba277u;
constant uint BCK_HASH_SELF_TY   = 0xe4898197u;
constant uint BCK_HASH_VEC_MAC   = 0x733050e5u;

// Builtin primitive scalar hashes (always Copy)
constant uint BCK_HASH_I64       = 0xc69b2266u;
constant uint BCK_HASH_U64       = 0x79fae712u;
constant uint BCK_HASH_I32       = 0xcaa7f4a5u;
constant uint BCK_HASH_U32       = 0x05f374b1u;
constant uint BCK_HASH_I16       = 0x56a2c0dbu;
constant uint BCK_HASH_U16       = 0x79ee1b1fu;
constant uint BCK_HASH_I8        = 0x9338fbb4u;
constant uint BCK_HASH_U8        = 0x0b42b2f8u;
constant uint BCK_HASH_ISIZE     = 0x298e017du;
constant uint BCK_HASH_USIZE     = 0x6b9c7a61u;
constant uint BCK_HASH_F32       = 0x84375ec4u;
constant uint BCK_HASH_F64       = 0x00435aebu;
constant uint BCK_HASH_BOOL      = 0xc894953du;
constant uint BCK_HASH_CHAR      = 0xa84c031du;

// Known mutating standard library method hashes (e.g. Vec::push)
constant uint BCK_HASH_PUSH      = 0x876fffddu;
constant uint BCK_HASH_POP       = 0x51335fd0u;
constant uint BCK_HASH_CLEAR     = 0x5c6e1222u;
constant uint BCK_HASH_INSERT    = 0xc6a39628u;
constant uint BCK_HASH_REMOVE    = 0xdb9215fdu;
constant uint BCK_HASH_SORT      = 0x042bc8d1u;
constant uint BCK_HASH_EXTEND    = 0xaa7d7949u;
constant uint BCK_HASH_SWAP      = 0x64ed874eu;
constant uint BCK_HASH_REVERSE   = 0x21506c05u;
constant uint BCK_HASH_FILL      = 0xb1ea6248u;
constant uint BCK_HASH_AS_MUT_SLICE = 0x68c0f791u;
constant uint BCK_HASH_SPLIT_AT_MUT      = 0xa95e3cbcu;
constant uint BCK_HASH_GET_MUT           = 0x4f8c06aeu;
constant uint BCK_HASH_EXTEND_FROM_SLICE = 0xfd0caf53u;
constant uint BCK_HASH_CHUNKS_MUT        = 0x3dc6ed7au;
constant uint BCK_HASH_POP_FIRST         = 0xec1fe6d9u;
constant uint BCK_HASH_POP_LAST          = 0xe97a8ee1u;
constant uint BCK_HASH_RETAIN            = 0x88bcc57cu;
constant uint BCK_HASH_PUSH_BACK         = 0xd87b08d5u;
constant uint BCK_HASH_PUSH_FRONT        = 0x869b9bc1u;
constant uint BCK_HASH_POP_FRONT         = 0xcd40a8e0u;
constant uint BCK_HASH_POP_BACK          = 0xff8bd52au;
constant uint BCK_HASH_FRONT_MUT         = 0x5ebd4079u;
constant uint BCK_HASH_BACK_MUT          = 0x356b5cdfu;
constant uint BCK_HASH_ITER              = 0xba385e67u;
constant uint BCK_HASH_ITER_MUT          = 0xfd69e41eu;
constant uint BCK_HASH_BYTES             = 0x65b1d004u;
constant uint BCK_HASH_CHARS             = 0x5da9662au;
constant uint BCK_HASH_LINES             = 0xe1e4263cu;
constant uint BCK_HASH_SPLIT_WHITESPACE  = 0xb87f8961u;
constant uint BCK_HASH_SPLIT             = 0x87b82de3u;
constant uint BCK_HASH_WINDOWS           = 0xd59726eau;
constant uint BCK_HASH_CHUNKS            = 0x5e0e1da3u;

// Known borrow-only macro hashes (println!, assert_eq!, etc.)
constant uint BCK_HASH_PRINTLN   = 0x18bff8a6u;
constant uint BCK_HASH_EPRINTLN  = 0xf275020du;
constant uint BCK_HASH_PRINT     = 0x16378a88u;
constant uint BCK_HASH_EPRINT    = 0x6e4f9a47u;
constant uint BCK_HASH_FORMAT    = 0xb99d8552u;
constant uint BCK_HASH_ASSERT    = 0xa5655c7bu;
constant uint BCK_HASH_ASSERT_EQ = 0xd1be88eeu;
constant uint BCK_HASH_ASSERT_NE = 0xb5ad13b9u;
constant uint BCK_HASH_DBG       = 0xc64cb42cu;
constant uint BCK_HASH_ERIS_WRITE_I64 = 0xe5db0862u;
constant uint BCK_HASH_ERIS_FMT_PUSH  = 0xbbaa532du;

// --- Shared Flat GPU Structs (exact 1:1 layout with src/borrowck.rs) ---

// 32-byte per-function span header
struct BckFnSpan {
    uint start_tok;
    uint end_tok;
    uint body_tok;
    uint name_tok;
    uint name_hash;
    uint flags;
    uint pad0;
    uint pad1;
};

// 32-byte uniform dispatch parameters
struct BckParams {
    uint num_tokens;
    uint num_fns;
    uint noncopy_mask;
    uint copy_mask;
    uint method_mask;
    uint ref_fn_mask;
    uint pad0;
    uint pad1;
};

// 32-byte per-function borrow-checker verdict
struct BckFnResult {
    uint error_code;
    uint error_tok;
    uint num_points;
    uint num_vars;
    uint num_loans;
    uint num_edges;
    uint liveness_iters;
    uint solver_iters;
};

// 10504-byte per-function CFG & Polonius Datalog base fact table (8-byte aligned, zero padding)
struct BckFnFacts {
    ulong pt_use[BCK_MAX_POINTS];
    ulong pt_def[BCK_MAX_POINTS];
    ulong pt_mutated[BCK_MAX_POINTS];
    ulong pt_moved[BCK_MAX_POINTS];
    ulong pt_reinit[BCK_MAX_POINTS];
    ulong pt_borrow_imm[BCK_MAX_POINTS];
    ulong pt_borrow_mut[BCK_MAX_POINTS];

    ulong var_is_move_mask;
    ulong var_is_param_ref_mask;
    ulong var_is_ref_mask;
    ulong var_is_mut_ref_mask;

    uint  pt_loan_issued[BCK_MAX_POINTS];
    uint  pt_tok[BCK_MAX_POINTS];
    uint  pt_ret_info[BCK_MAX_POINTS];

    uint  loan_var[BCK_MAX_LOANS];
    uint  loan_tok[BCK_MAX_LOANS];
    uint  var_init_loans[BCK_MAX_VARS];

    uint  edges[BCK_MAX_EDGES];
    uint  subsets[BCK_MAX_SUBSETS];

    uint  loan_mut_mask;
    uint  loan_local_mask;
    uint  num_points;
    uint  num_vars;
    uint  num_loans;
    uint  num_edges;
    uint  num_subsets;
    uint  fn_flags;
    uint  early_err_code;
    uint  early_err_tok;
};

// Thread-local iterative control-flow frame (28 bytes)
struct BckCtrlFrame {
    uint kind;
    uint pt_a;          // cond_pt (IF_THEN), hdr_pt (LOOP), scrut_pt (MATCH/MATCH_ARM)
    uint pt_b;          // join_pt (IF/MATCH), exit_pt (LOOP)
    uint assign_target; // BCK_NO_VAR or var_id receiving branch value
    uint assign_flags;  // bit 0: is_let, bit 1: is_mut_assign, bit 2: is_ret_stmt
    uint is_tail_ctx;   // 1 if tail expr in this block returns from enclosing fn
    uint pad0;
};

// Thread-local fact-extractor context (~1.1 KB)
struct BckExtractCtx {
    uint         var_hashes[BCK_MAX_VARS];
    uint         var_scopes[BCK_MAX_VARS];
    ulong        var_active_mask;
    uint         scope_depth;
    uint         cur_pt;
    uint         ctrl_sp;
    uint         pad0;
    BckCtrlFrame ctrl[BCK_MAX_CTRL_DEPTH];
};

// Thread-local call-argument borrow tracking frame inside expression scanning
struct BckCallFrame {
    ulong arg_imm_mask;
    ulong arg_mut_mask;
    ulong arg_use_mask;
    ulong arg_move_mask;
    uint  paren_depth;
    uint  is_borrow_macro;
    uint  propagate_ref_target; // BCK_NO_VAR or target_var when callee returns ref
    uint  pad0;
};

// --- Small Inline Helpers ---

inline bool bck_is_self_val(Token t) {
    return t.kind == TOK_KW_SELF_VAL || (t.kind == TOK_IDENT && t.data == BCK_HASH_SELF);
}

inline bool bck_is_self_ty(Token t) {
    return t.kind == TOK_KW_SELF_TY || (t.kind == TOK_IDENT && t.data == BCK_HASH_SELF_TY);
}

inline bool bck_is_primitive_copy_hash(uint h) {
    return h == BCK_HASH_I64 || h == BCK_HASH_U64
        || h == BCK_HASH_I32 || h == BCK_HASH_U32
        || h == BCK_HASH_I16 || h == BCK_HASH_U16
        || h == BCK_HASH_I8  || h == BCK_HASH_U8
        || h == BCK_HASH_ISIZE || h == BCK_HASH_USIZE
        || h == BCK_HASH_F32 || h == BCK_HASH_F64
        || h == BCK_HASH_BOOL || h == BCK_HASH_CHAR;
}

inline bool bck_is_builtin_noncopy_hash(uint h) {
    return h == BCK_HASH_VEC || h == BCK_HASH_BOX || h == BCK_HASH_STRING
        || h == BCK_HASH_HASHMAP || h == BCK_HASH_HASHSET
        || h == BCK_HASH_BTREEMAP || h == BCK_HASH_BTREESET;
}

inline bool bck_is_mutating_std_method(uint h) {
    return h == BCK_HASH_PUSH || h == BCK_HASH_POP || h == BCK_HASH_CLEAR
        || h == BCK_HASH_INSERT || h == BCK_HASH_REMOVE || h == BCK_HASH_SORT
        || h == BCK_HASH_EXTEND || h == BCK_HASH_SWAP || h == BCK_HASH_REVERSE || h == BCK_HASH_FILL
        || h == BCK_HASH_AS_MUT_SLICE || h == BCK_HASH_SPLIT_AT_MUT || h == BCK_HASH_GET_MUT
        || h == BCK_HASH_EXTEND_FROM_SLICE || h == BCK_HASH_CHUNKS_MUT
        || h == BCK_HASH_PUSH_BACK || h == BCK_HASH_PUSH_FRONT
        || h == BCK_HASH_POP_FRONT || h == BCK_HASH_POP_BACK
        || h == BCK_HASH_FRONT_MUT || h == BCK_HASH_BACK_MUT
        || h == BCK_HASH_POP_FIRST || h == BCK_HASH_POP_LAST || h == BCK_HASH_RETAIN;
}

inline bool bck_is_borrow_macro_hash(uint h) {
    return h == BCK_HASH_PRINTLN || h == BCK_HASH_EPRINTLN
        || h == BCK_HASH_PRINT || h == BCK_HASH_EPRINT
        || h == BCK_HASH_FORMAT || h == BCK_HASH_ASSERT
        || h == BCK_HASH_ASSERT_EQ || h == BCK_HASH_ASSERT_NE
        || h == BCK_HASH_DBG;
}

inline bool bck_is_assign_op(uint k) {
    return k >= TOK_EQ && k <= TOK_SHR_EQ;
}

inline bool bck_is_binary_op(uint k) {
    return (k >= TOK_PLUS && k <= TOK_PIPE_PIPE && k != TOK_BANG)
        || k == TOK_KW_AS || k == TOK_DOT_DOT || k == TOK_DOT_DOT_EQ;
}

inline void bck_hashset_insert(
    device atomic_uint* table,
    uint                mask,
    uint                key
) {
    if (key == 0u) return;
    uint slot = key & mask;
    uint max_steps = mask + 64u;
    for (uint step = 0u; step < max_steps; step++) {
        uint expected = 0u;
        if (atomic_compare_exchange_weak_explicit(
                &table[slot], &expected, key,
                memory_order_relaxed, memory_order_relaxed)) {
            return;
        }
        if (expected == 0u) continue;
        if (expected == key) return;
        slot = (slot + 1u) & mask;
    }
}

inline bool bck_hashset_contains(
    device const uint* table,
    uint               mask,
    uint               key
) {
    if (key == 0u) return false;
    uint slot = key & mask;
    for (uint probe = 0u; probe <= mask; probe++) {
        uint h = table[slot];
        if (h == 0u) return false;
        if (h == key) return true;
        slot = (slot + 1u) & mask;
    }
    return false;
}

inline void bck_hashmap_insert(
    device atomic_uint* keys,
    device atomic_uint* vals,
    uint                mask,
    uint                key,
    uint                val
) {
    if (key == 0u) return;
    uint slot = key & mask;
    uint max_steps = mask + 64u;
    for (uint step = 0u; step < max_steps; step++) {
        uint expected = 0u;
        bool claimed = atomic_compare_exchange_weak_explicit(
            &keys[slot], &expected, key,
            memory_order_relaxed, memory_order_relaxed);
        if (claimed || expected == key) {
            uint cur = atomic_load_explicit(&vals[slot], memory_order_relaxed);
            for (uint r = 0u; r < 16u; r++) {
                if (val <= cur) break;
                if (atomic_compare_exchange_weak_explicit(
                        &vals[slot], &cur, val,
                        memory_order_relaxed, memory_order_relaxed)) {
                    break;
                }
            }
            return;
        }
        if (expected == 0u) continue;
        slot = (slot + 1u) & mask;
    }
}

inline uint bck_hashmap_lookup(
    device const uint* keys,
    device const uint* vals,
    uint               mask,
    uint               key
) {
    if (key == 0u) return 0u;
    uint slot = key & mask;
    for (uint probe = 0u; probe <= mask; probe++) {
        uint h = keys[slot];
        if (h == 0u) return 0u;
        if (h == key) return vals[slot];
        slot = (slot + 1u) & mask;
    }
    return 0u;
}

inline bool bck_is_noncopy_type_hash(
    uint               h,
    device const uint* noncopy_hashes,
    uint               noncopy_mask
) {
    if (bck_is_primitive_copy_hash(h)) return false;
    if (bck_is_builtin_noncopy_hash(h)) return true;
    return bck_hashset_contains(noncopy_hashes, noncopy_mask, h);
}

inline void bck_add_edge(device BckFnFacts& facts, uint from_pt, uint to_pt) {
    if (from_pt >= BCK_MAX_POINTS || to_pt >= BCK_MAX_POINTS) return;
    if (from_pt == BCK_NO_PT || to_pt == BCK_NO_PT) return;
    uint e = facts.num_edges;
    if (e >= BCK_MAX_EDGES) return;
    facts.edges[e] = (from_pt << 8) | to_pt;
    facts.num_edges = e + 1u;
}

inline uint bck_alloc_pt(device BckFnFacts& facts, uint tok_idx) {
    uint p = facts.num_points;
    if (p >= BCK_MAX_POINTS) return BCK_NO_PT;
    facts.num_points = p + 1u;
    facts.pt_tok[p] = tok_idx;
    facts.pt_ret_info[p] = BCK_NO_VAR;
    return p;
}

inline uint bck_chain_pt(
    device BckFnFacts&    facts,
    thread BckExtractCtx& ctx,
    uint                  tok_idx
) {
    uint p = bck_alloc_pt(facts, tok_idx);
    if (p != BCK_NO_PT && ctx.cur_pt != BCK_NO_PT) {
        bck_add_edge(facts, ctx.cur_pt, p);
    }
    ctx.cur_pt = p;
    return p;
}

inline void bck_add_subset(device BckFnFacts& facts, uint from_v, uint to_v) {
    if (from_v >= BCK_MAX_VARS || to_v >= BCK_MAX_VARS || from_v == to_v) return;
    uint s = facts.num_subsets;
    if (s >= BCK_MAX_SUBSETS) return;
    uint packed = (from_v << 8) | to_v;
    for (uint i = 0u; i < s; i++) {
        if (facts.subsets[i] == packed) return;
    }
    facts.subsets[s] = packed;
    facts.num_subsets = s + 1u;
}

inline uint bck_alloc_loan(
    device BckFnFacts& facts,
    uint               var_id,
    bool               is_mut,
    bool               is_local,
    uint               tok_idx
) {
    uint l = facts.num_loans;
    if (l >= BCK_MAX_LOANS) return BCK_INVALID_U32;
    facts.num_loans = l + 1u;
    facts.loan_var[l] = var_id;
    facts.loan_tok[l] = tok_idx;
    if (is_mut) {
        facts.loan_mut_mask |= (1u << l);
    }
    if (is_local) {
        facts.loan_local_mask |= (1u << l);
    }
    return l;
}

inline uint bck_lookup_var(
    thread const BckExtractCtx& ctx,
    uint                        num_vars,
    uint                        name_hash
) {
    uint found = BCK_NO_VAR;
    for (uint i = 0u; i < num_vars; i++) {
        if (((ctx.var_active_mask & (1UL << i)) != 0UL) && (ctx.var_hashes[i] == name_hash)) {
            found = i;
        }
    }
    return found;
}

inline uint bck_declare_var(
    device BckFnFacts&    facts,
    thread BckExtractCtx& ctx,
    uint                  name_hash
) {
    uint v = facts.num_vars;
    if (v < BCK_MAX_VARS) {
        facts.num_vars = v + 1u;
    } else {
        uint existing = bck_lookup_var(ctx, BCK_MAX_VARS, name_hash);
        if (existing == BCK_NO_VAR) return BCK_NO_VAR;
        v = existing;
    }
    ctx.var_hashes[v] = name_hash;
    ctx.var_scopes[v] = ctx.scope_depth;
    ctx.var_active_mask |= (1UL << v);
    return v;
}

inline void bck_pop_scope(thread BckExtractCtx& ctx, uint num_vars) {
    for (uint i = 0u; i < num_vars; i++) {
        if (((ctx.var_active_mask & (1UL << i)) != 0UL) && (ctx.var_scopes[i] >= ctx.scope_depth)) {
            ctx.var_active_mask &= ~(1UL << i);
        }
    }
    if (ctx.scope_depth > 0u) {
        ctx.scope_depth = ctx.scope_depth - 1u;
    }
}

inline void bck_push_ctrl(
    thread BckExtractCtx& ctx,
    uint kind,
    uint pt_a,
    uint pt_b,
    uint assign_target,
    uint assign_flags,
    uint is_tail_ctx
) {
    if (ctx.ctrl_sp >= BCK_MAX_CTRL_DEPTH) return;
    uint idx = ctx.ctrl_sp;
    ctx.ctrl[idx].kind = kind;
    ctx.ctrl[idx].pt_a = pt_a;
    ctx.ctrl[idx].pt_b = pt_b;
    ctx.ctrl[idx].assign_target = assign_target;
    ctx.ctrl[idx].assign_flags = assign_flags;
    ctx.ctrl[idx].is_tail_ctx = is_tail_ctx;
    ctx.ctrl[idx].pad0 = 0u;
    ctx.ctrl_sp = idx + 1u;
}

inline void bck_set_ret_var(device BckFnFacts& facts, uint pt, uint var_id) {
    if (pt >= BCK_MAX_POINTS || var_id >= BCK_MAX_VARS) return;
    facts.pt_ret_info[pt] = (facts.pt_ret_info[pt] & ~BCK_RET_VAR_MASK) | (var_id & BCK_RET_VAR_MASK);
}

// --- Non-inlined Parsing & Extraction Helpers (strictly forward, zero recursion) ---

__attribute__((noinline))
static uint bck_skip_angles(device const Token* tokens, uint pos, uint limit) {
    if (pos >= limit || tokens[pos].kind != TOK_LT) return pos;
    uint depth = 0u;
    uint p = pos;
    for (uint step = 0u; step < (limit - pos); step++) {
        if (p >= limit) break;
        uint k = tokens[p].kind;
        p++;
        if (k == TOK_LT) {
            depth++;
        } else if (k == TOK_GT) {
            if (depth > 0u) depth = depth - 1u;
            if (depth == 0u) return p;
        } else if (k == TOK_SHR) {
            if (depth >= 2u) {
                depth = depth - 2u;
            } else {
                depth = 0u;
            }
            if (depth == 0u) return p;
        } else if (k == TOK_SEMI || k == TOK_LBRACE || k == TOK_RBRACE) {
            return p;
        }
    }
    return p;
}

__attribute__((noinline))
static uint bck_skip_balanced(
    device const Token* tokens,
    uint                pos,
    uint                limit,
    uint                open_kind,
    uint                close_kind
) {
    if (pos >= limit || tokens[pos].kind != open_kind) return pos;
    uint depth = 0u;
    uint p = pos;
    for (uint step = 0u; step < (limit - pos); step++) {
        if (p >= limit) break;
        uint k = tokens[p].kind;
        p++;
        if (k == open_kind) {
            depth++;
        } else if (k == close_kind) {
            if (depth > 0u) depth = depth - 1u;
            if (depth == 0u) return p;
        }
    }
    return p;
}

__attribute__((noinline))
static uint bck_parse_type_flags(
    device const Token* tokens,
    thread uint&        pos,
    uint                limit,
    device const uint*  noncopy_hashes,
    uint                noncopy_mask
) {
    uint flags = 0u;
    if (pos >= limit) return flags;

    uint k = tokens[pos].kind;
    if (k == TOK_AMP || k == TOK_AMP_AMP) {
        flags |= BCK_TY_IS_REF;
        pos++;
        // Skip optional lifetime `'a`
        if (pos < limit && tokens[pos].kind == TOK_APOSTROPHE) {
            pos++;
            if (pos < limit && tokens[pos].kind == TOK_IDENT) pos++;
        }
        if (pos < limit && tokens[pos].kind == TOK_KW_MUT) {
            flags |= BCK_TY_IS_MUT_REF;
            pos++;
        }
        // Skip inner referenced type
        if (pos < limit) {
            uint ik = tokens[pos].kind;
            if (ik == TOK_LBRACKET) {
                pos = bck_skip_balanced(tokens, pos, limit, TOK_LBRACKET, TOK_RBRACKET);
            } else if (ik == TOK_LPAREN) {
                pos = bck_skip_balanced(tokens, pos, limit, TOK_LPAREN, TOK_RPAREN);
            } else if (ik == TOK_IDENT || bck_is_self_ty(tokens[pos])) {
                pos++;
                if (pos < limit && tokens[pos].kind == TOK_LT) {
                    pos = bck_skip_angles(tokens, pos, limit);
                }
            }
        }
        return flags;
    }

    if (k == TOK_LBRACKET) {
        uint end_br = bck_skip_balanced(tokens, pos, limit, TOK_LBRACKET, TOK_RBRACKET);
        uint inner = pos + 1u;
        if (inner < end_br) {
            uint ik = tokens[inner].kind;
            if (ik == TOK_IDENT || bck_is_self_ty(tokens[inner])) {
                if (bck_is_self_ty(tokens[inner])
                    || bck_is_noncopy_type_hash(tokens[inner].data, noncopy_hashes, noncopy_mask)) {
                    flags |= BCK_TY_IS_MOVE;
                }
            }
        }
        pos = end_br;
        return flags;
    }

    if (k == TOK_LPAREN) {
        uint end_p = bck_skip_balanced(tokens, pos, limit, TOK_LPAREN, TOK_RPAREN);
        uint scan = pos + 1u;
        bool saw_amp = false;
        for (uint step = 0u; step < (end_p - pos); step++) {
            if (scan >= end_p) break;
            uint tk = tokens[scan].kind;
            if (tk == TOK_AMP || tk == TOK_AMP_AMP) {
                saw_amp = true;
            } else if (tk == TOK_COMMA) {
                saw_amp = false;
            } else if (!saw_amp && (tk == TOK_IDENT || bck_is_self_ty(tokens[scan]))) {
                if (bck_is_self_ty(tokens[scan])
                    || bck_is_noncopy_type_hash(tokens[scan].data, noncopy_hashes, noncopy_mask)) {
                    flags |= BCK_TY_IS_MOVE;
                }
            }
            scan++;
        }
        pos = end_p;
        return flags;
    }

    if (k == TOK_IDENT || bck_is_self_ty(tokens[pos])) {
        if (bck_is_self_ty(tokens[pos])
            || bck_is_noncopy_type_hash(tokens[pos].data, noncopy_hashes, noncopy_mask)) {
            flags |= BCK_TY_IS_MOVE;
        }
        pos++;
        // Handle path segments `mod::Type<...>`
        for (uint seg = 0u; seg < 4u; seg++) {
            if (pos + 1u < limit && tokens[pos].kind == TOK_COLON_COLON) {
                pos++;
                if (pos < limit && tokens[pos].kind == TOK_IDENT) {
                    if (bck_is_noncopy_type_hash(tokens[pos].data, noncopy_hashes, noncopy_mask)) {
                        flags |= BCK_TY_IS_MOVE;
                    }
                    pos++;
                }
            } else {
                break;
            }
        }
        if (pos < limit && tokens[pos].kind == TOK_LT) {
            pos = bck_skip_angles(tokens, pos, limit);
        }
        return flags;
    }

    if (k == TOK_BANG) {
        pos++;
    }
    return flags;
}

__attribute__((noinline))
static uint bck_find_cond_end(
    device const Token* tokens,
    uint                pos,
    uint                limit,
    device const uint*  noncopy_hashes,
    uint                noncopy_mask
) {
    uint p = pos;
    uint paren = 0u;
    uint brack = 0u;
    uint brace = 0u;
    for (uint step = 0u; step < (limit - pos); step++) {
        if (p >= limit) break;
        uint k = tokens[p].kind;
        if (k == TOK_LPAREN) {
            paren++;
        } else if (k == TOK_RPAREN) {
            if (paren > 0u) paren = paren - 1u;
        } else if (k == TOK_LBRACKET) {
            brack++;
        } else if (k == TOK_RBRACKET) {
            if (brack > 0u) brack = brack - 1u;
        } else if (k == TOK_LBRACE) {
            if (paren == 0u && brack == 0u && brace == 0u) {
                bool is_struct_lit = false;
                if (p > pos) {
                    Token prev = tokens[p - 1u];
                    if ((prev.kind == TOK_IDENT && bck_hashset_contains(noncopy_hashes, noncopy_mask, prev.data))
                        || bck_is_self_ty(prev)) {
                        if (p + 2u < limit && tokens[p + 1u].kind == TOK_IDENT && tokens[p + 2u].kind == TOK_COLON) {
                            is_struct_lit = true;
                        } else if (p + 1u < limit && tokens[p + 1u].kind == TOK_RBRACE) {
                            is_struct_lit = true;
                        }
                    }
                }
                if (!is_struct_lit) {
                    return p;
                }
            }
            brace++;
        } else if (k == TOK_RBRACE) {
            if (brace > 0u) {
                brace = brace - 1u;
            } else {
                return p;
            }
        }
        p++;
    }
    return p;
}

__attribute__((noinline))
static uint bck_find_stmt_end(device const Token* tokens, uint pos, uint limit) {
    uint p = pos;
    uint paren = 0u;
    uint brack = 0u;
    uint brace = 0u;
    for (uint step = 0u; step < (limit - pos); step++) {
        if (p >= limit) break;
        uint k = tokens[p].kind;
        if (k == TOK_LPAREN) {
            paren++;
        } else if (k == TOK_RPAREN) {
            if (paren > 0u) paren = paren - 1u;
        } else if (k == TOK_LBRACKET) {
            brack++;
        } else if (k == TOK_RBRACKET) {
            if (brack > 0u) brack = brack - 1u;
        } else if (k == TOK_LBRACE) {
            brace++;
        } else if (k == TOK_RBRACE) {
            if (brace == 0u && paren == 0u && brack == 0u) {
                return p;
            }
            if (brace > 0u) brace = brace - 1u;
        } else if (k == TOK_SEMI && paren == 0u && brack == 0u && brace == 0u) {
            return p;
        }
        p++;
    }
    return p;
}

__attribute__((noinline))
static bool bck_is_tail_after_if(
    device const Token* tokens,
    uint                if_tok,
    uint                limit,
    device const uint*  noncopy_hashes,
    uint                noncopy_mask
) {
    uint p = if_tok;
    for (uint chain = 0u; chain < 16u; chain++) {
        if (p >= limit || tokens[p].kind != TOK_KW_IF) return false;
        p++;
        p = bck_find_cond_end(tokens, p, limit, noncopy_hashes, noncopy_mask);
        if (p >= limit || tokens[p].kind != TOK_LBRACE) return false;
        p = bck_skip_balanced(tokens, p, limit, TOK_LBRACE, TOK_RBRACE);
        if (p < limit && tokens[p].kind == TOK_KW_ELSE) {
            p++;
            if (p < limit && tokens[p].kind == TOK_KW_IF) {
                continue;
            }
            if (p < limit && tokens[p].kind == TOK_LBRACE) {
                p = bck_skip_balanced(tokens, p, limit, TOK_LBRACE, TOK_RBRACE);
            }
            break;
        }
        break;
    }
    return (p < limit && tokens[p].kind == TOK_RBRACE);
}

__attribute__((noinline))
static bool bck_range_has_ident(device const Token* tokens, uint start, uint end) {
    for (uint p = start; p < end; p++) {
        uint k = tokens[p].kind;
        if (k == TOK_IDENT || k == TOK_KW_SELF_VAL) return true;
    }
    return false;
}

// Scan a flat expression `[expr_start, expr_end)` and record uses, moves, borrows, loans,
// origin subsets, and intra-statement conflicts at program point `pt`.
__attribute__((noinline))
static void bck_scan_expr(
    device const Token*   tokens,
    uint                  expr_start,
    uint                  expr_end,
    device const uint*    noncopy_hashes,
    uint                  noncopy_mask,
    device const uint*    copy_hashes,
    uint                  copy_mask,
    device const uint*    method_hashes,
    device const uint*    method_kinds,
    uint                  method_mask,
    device const uint*    fn_ret_hashes,
    device const uint*    fn_ret_kinds,
    uint                  fn_ret_mask,
    device BckFnFacts&    facts,
    thread BckExtractCtx& ctx,
    uint                  pt,
    uint                  target_var,
    bool                  is_let_init,
    bool                  is_ret_expr
) {
    if (pt >= BCK_MAX_POINTS || expr_start >= expr_end) return;

    uint s = expr_start;
    uint e = expr_end;

    // Unwrap matching outer parentheses: `(&x)` -> `&x`, `(r)` -> `r`
    for (uint unwrap = 0u; unwrap < 8u; unwrap++) {
        if (e > s + 1u && tokens[s].kind == TOK_LPAREN && tokens[e - 1u].kind == TOK_RPAREN) {
            uint match_end = bck_skip_balanced(tokens, s, e, TOK_LPAREN, TOK_RPAREN);
            if (match_end == e) {
                s++;
                e = e - 1u;
                continue;
            }
        }
        break;
    }
    if (s >= e) return;

    // Check if there is any top-level binary operator inside `[s, e)`
    bool has_top_binop = false;
    {
        uint pd = 0u;
        uint bd = 0u;
        uint cd = 0u;
        bool exp_val = true;
        for (uint p = s; p < e; p++) {
            uint k = tokens[p].kind;
            if (k == TOK_LPAREN) { pd++; exp_val = true; continue; }
            if (k == TOK_RPAREN) { if (pd > 0u) pd = pd - 1u; exp_val = false; continue; }
            if (k == TOK_LBRACKET) { bd++; exp_val = true; continue; }
            if (k == TOK_RBRACKET) { if (bd > 0u) bd = bd - 1u; exp_val = false; continue; }
            if (k == TOK_LBRACE) { cd++; exp_val = true; continue; }
            if (k == TOK_RBRACE) { if (cd > 0u) cd = cd - 1u; exp_val = false; continue; }
            if (pd == 0u && bd == 0u && cd == 0u) {
                if (!exp_val && bck_is_binary_op(k)) {
                    has_top_binop = true;
                    break;
                }
                if (k == TOK_IDENT || k == TOK_INT || k == TOK_STRING || k == TOK_CHAR
                    || (k >= TOK_FLOAT && k <= TOK_INT_I32)
                    || k == TOK_KW_TRUE || k == TOK_KW_FALSE || k == TOK_KW_SELF_VAL) {
                    exp_val = false;
                } else if (k == TOK_DOT || k == TOK_COLON_COLON) {
                    exp_val = true;
                } else {
                    exp_val = true;
                }
            }
        }
    }

    // --- Fast-path Shape A: Pure top-level borrow `& [mut] place` ---
    if (!has_top_binop && (tokens[s].kind == TOK_AMP || tokens[s].kind == TOK_AMP_AMP)) {
        uint amp_tok = s;
        uint p = s + 1u;
        bool is_mut = false;
        if (p < e && tokens[p].kind == TOK_KW_MUT) {
            is_mut = true;
            p++;
        }
        bool is_reborrow_deref = false;
        if (p < e && tokens[p].kind == TOK_STAR) {
            is_reborrow_deref = true;
            p++;
        }
        if (p < e && tokens[p].kind == TOK_LPAREN) {
            p++;
        }
        if (p < e && (tokens[p].kind == TOK_IDENT || bck_is_self_val(tokens[p]))) {
            uint h = bck_is_self_val(tokens[p]) ? BCK_HASH_SELF : tokens[p].data;
            uint v = bck_lookup_var(ctx, facts.num_vars, h);
            uint after_base = p + 1u;
            bool has_field_or_idx = (after_base < e)
                && (tokens[after_base].kind == TOK_DOT || tokens[after_base].kind == TOK_LBRACKET);
            if (v < BCK_MAX_VARS) {
                ulong vbit = 1UL << v;
                facts.pt_use[pt] |= vbit;
                bool v_is_ref = (facts.var_is_ref_mask & vbit) != 0UL;
                bool v_is_param_ref = (facts.var_is_param_ref_mask & vbit) != 0UL;

                if (is_reborrow_deref || (v_is_ref && has_field_or_idx)) {
                    // Reborrowing through a reference (`&*r`, `&p.x` where `p: &Point`):
                    // propagates `v`'s origin rather than borrowing local stack storage of `v`!
                    if (is_mut && v_is_ref && ((facts.var_is_mut_ref_mask & vbit) == 0UL)) {
                        facts.pt_ret_info[pt] |= BCK_RET_IMMEDIATE_CONFLICT;
                    }
                    if (target_var < BCK_MAX_VARS) {
                        facts.var_is_ref_mask |= (1UL << target_var);
                        if (is_mut) facts.var_is_mut_ref_mask |= (1UL << target_var);
                        bck_add_subset(facts, v, target_var);
                    }
                    if (is_ret_expr) {
                        bck_set_ret_var(facts, pt, v);
                    }
                } else {
                    if (is_mut) {
                        facts.pt_borrow_mut[pt] |= vbit;
                    } else {
                        facts.pt_borrow_imm[pt] |= vbit;
                    }
                    bool is_local = !v_is_param_ref;
                    uint lid = bck_alloc_loan(facts, v, is_mut, is_local, amp_tok);
                    if (lid != BCK_INVALID_U32) {
                        facts.pt_loan_issued[pt] |= (1u << lid);
                        if (target_var < BCK_MAX_VARS) {
                            facts.var_init_loans[target_var] |= (1u << lid);
                            facts.var_is_ref_mask |= (1UL << target_var);
                            if (is_mut) {
                                facts.var_is_mut_ref_mask |= (1UL << target_var);
                            }
                        }
                    }
                    if (is_ret_expr && is_local) {
                        facts.pt_ret_info[pt] |= BCK_RET_DIRECT_LOCAL_REF;
                    }
                }
            }
            // Scan any index expressions `[idx]` inside the place `&a[idx]`
            uint scan = after_base;
            for (uint step = 0u; step < (e - after_base); step++) {
                if (scan >= e) break;
                if (tokens[scan].kind == TOK_LBRACKET) {
                    uint idx_end = bck_skip_balanced(tokens, scan, e, TOK_LBRACKET, TOK_RBRACKET);
                    if (idx_end > scan + 1u) {
                        uint idx_inner = idx_end - 1u;
                        for (uint ip = scan + 1u; ip < idx_inner; ip++) {
                            if (tokens[ip].kind == TOK_IDENT) {
                                uint iv = bck_lookup_var(ctx, facts.num_vars, tokens[ip].data);
                                if (iv < BCK_MAX_VARS) {
                                    facts.pt_use[pt] |= (1UL << iv);
                                }
                            }
                        }
                    }
                    scan = idx_end;
                    continue;
                }
                scan++;
            }
        }
        return;
    }

    // --- Fast-path Shape B: Bare local variable `v` ---
    if (!has_top_binop && (e == s + 1u) && (tokens[s].kind == TOK_IDENT || bck_is_self_val(tokens[s]))) {
        uint h = bck_is_self_val(tokens[s]) ? BCK_HASH_SELF : tokens[s].data;
        uint v = bck_lookup_var(ctx, facts.num_vars, h);
        if (v < BCK_MAX_VARS) {
            ulong vbit = 1UL << v;
            facts.pt_use[pt] |= vbit;
            if ((facts.var_is_move_mask & vbit) != 0UL) {
                facts.pt_moved[pt] |= vbit;
                if (is_let_init && target_var < BCK_MAX_VARS) {
                    facts.var_is_move_mask |= (1UL << target_var);
                }
            }
            if ((facts.var_is_ref_mask & vbit) != 0UL) {
                if (target_var < BCK_MAX_VARS) {
                    facts.var_is_ref_mask |= (1UL << target_var);
                    if ((facts.var_is_mut_ref_mask & vbit) != 0UL) {
                        facts.var_is_mut_ref_mask |= (1UL << target_var);
                    }
                    bck_add_subset(facts, v, target_var);
                }
                if (is_ret_expr) {
                    bck_set_ret_var(facts, pt, v);
                }
            } else if (is_ret_expr && ((facts.fn_flags & BCK_FN_RETURNS_REF) != 0u)) {
                bck_set_ret_var(facts, pt, v);
            }
        }
        return;
    }

    // --- Shape C: General expression scan ---
    // Detect Move-type production for `let target = <non-Copy constructor>`
    // Only apply when the constructor/call spans the ENTIRE RHS expression (so trailing
    // `.unwrap()`, `.len()`, `.field`, `?`, etc. do NOT inherit the receiver's Move type!).
    if (is_let_init && target_var < BCK_MAX_VARS && !has_top_binop) {
        Token t0 = tokens[s];
        if (t0.kind == TOK_IDENT || bck_is_self_ty(t0)) {
            uint after_t0 = s + 1u;
            if (after_t0 < e && tokens[after_t0].kind == TOK_COLON_COLON
                && after_t0 + 1u < e && tokens[after_t0 + 1u].kind == TOK_LT) {
                after_t0 = bck_skip_angles(tokens, after_t0 + 1u, e);
            }
            if (after_t0 < e && tokens[after_t0].kind == TOK_LBRACE) {
                uint end_lit = bck_skip_balanced(tokens, after_t0, e, TOK_LBRACE, TOK_RBRACE);
                // Struct literal `Point { x: 1, y: 2 }` -> Move unless explicitly `#[derive(Copy)]`
                if (end_lit == e && (bck_is_self_ty(t0) || !bck_hashset_contains(copy_hashes, copy_mask, t0.data))) {
                    facts.var_is_move_mask |= (1UL << target_var);
                }
            } else if (s + 1u < e && tokens[s + 1u].kind == TOK_COLON_COLON) {
                uint q = s + 1u;
                for (uint ps = 0u; ps < 8u && q < e; ps++) {
                    if (tokens[q].kind == TOK_COLON_COLON) {
                        q++;
                        if (q < e && tokens[q].kind == TOK_LT) {
                            q = bck_skip_angles(tokens, q, e);
                        } else if (q < e && tokens[q].kind == TOK_IDENT) {
                            q++;
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                if (q < e && tokens[q].kind == TOK_LPAREN) {
                    q = bck_skip_balanced(tokens, q, e, TOK_LPAREN, TOK_RPAREN);
                } else if (q < e && tokens[q].kind == TOK_LBRACE) {
                    q = bck_skip_balanced(tokens, q, e, TOK_LBRACE, TOK_RBRACE);
                }
                if (q == e && (bck_is_self_ty(t0) || bck_is_noncopy_type_hash(t0.data, noncopy_hashes, noncopy_mask))) {
                    facts.var_is_move_mask |= (1UL << target_var);
                }
            } else if (t0.kind == TOK_IDENT && t0.data == BCK_HASH_VEC_MAC
                       && s + 1u < e && tokens[s + 1u].kind == TOK_BANG) {
                facts.var_is_move_mask |= (1UL << target_var);
            } else if (t0.kind == TOK_IDENT && s + 1u < e && tokens[s + 1u].kind == TOK_LPAREN) {
                uint end_call = bck_skip_balanced(tokens, s + 1u, e, TOK_LPAREN, TOK_RPAREN);
                if (end_call == e) {
                    uint rk = bck_hashmap_lookup(fn_ret_hashes, fn_ret_kinds, fn_ret_mask, t0.data);
                    if (rk == BCK_FNRET_MOVE) {
                        facts.var_is_move_mask |= (1UL << target_var);
                    } else if (rk == BCK_FNRET_REF) {
                        facts.var_is_ref_mask |= (1UL << target_var);
                    }
                }
            }
        }
    }

    // Iterative left-to-right scan tracking call-argument borrow overlap & struct-literal fields
    BckCallFrame call_stack[BCK_MAX_CALL_DEPTH];
    uint call_sp = 0u;
    uint paren_depth = 0u;
    uint brace_depth_rel = 0u;
    ulong struct_brace_mask = 0UL;
    ulong expr_moved_mask = 0UL;
    bool expect_value = true;
    bool at_struct_field_pos = false;
    bool next_is_deref = false;

    uint p = s;
    for (uint step = 0u; step < (e - s) + 2u; step++) {
        if (p >= e) break;
        uint guard = p;
        Token tok = tokens[p];
        uint k = tok.kind;

        // Track closing delimiters
        if (k == TOK_RPAREN) {
            if (call_sp > 0u && call_stack[call_sp - 1u].paren_depth == paren_depth) {
                call_sp = call_sp - 1u;
            }
            if (paren_depth > 0u) paren_depth = paren_depth - 1u;
            expect_value = false;
            next_is_deref = false;
            p++;
            continue;
        }
        if (k == TOK_RBRACE) {
            if (brace_depth_rel > 0u) {
                struct_brace_mask &= ~(1UL << (brace_depth_rel & 63u));
                brace_depth_rel = brace_depth_rel - 1u;
            }
            at_struct_field_pos = false;
            expect_value = false;
            next_is_deref = false;
            p++;
            continue;
        }
        if (k == TOK_RBRACKET) {
            expect_value = false;
            next_is_deref = false;
            p++;
            continue;
        }
        if (k == TOK_COMMA) {
            expect_value = true;
            next_is_deref = false;
            if (brace_depth_rel > 0u && ((struct_brace_mask & (1UL << (brace_depth_rel & 63u))) != 0UL)) {
                at_struct_field_pos = true;
            }
            p++;
            continue;
        }
        if (k == TOK_LPAREN) {
            paren_depth++;
            expect_value = true;
            next_is_deref = false;
            p++;
            continue;
        }
        if (k == TOK_LBRACKET) {
            expect_value = true;
            next_is_deref = false;
            p++;
            continue;
        }
        if (k == TOK_LBRACE) {
            brace_depth_rel++;
            expect_value = true;
            next_is_deref = false;
            p++;
            continue;
        }

        // Skip `as Type`
        if (k == TOK_KW_AS) {
            p++;
            bck_parse_type_flags(tokens, p, e, noncopy_hashes, noncopy_mask);
            expect_value = false;
            next_is_deref = false;
            if (p <= guard) p = guard + 1u;
            continue;
        }

        // Skip field name in struct literal `Point { field: expr }`
        if (at_struct_field_pos && k == TOK_IDENT && p + 1u < e && tokens[p + 1u].kind == TOK_COLON) {
            at_struct_field_pos = false;
            expect_value = true;
            p += 2u;
            continue;
        }
        at_struct_field_pos = false;

        // Unary dereference `*expr`
        if (k == TOK_STAR && expect_value) {
            next_is_deref = true;
            expect_value = true;
            p++;
            continue;
        }

        // Unary borrow `&x` / `&mut x` inside expression or call arguments
        if ((k == TOK_AMP || k == TOK_AMP_AMP) && expect_value) {
            uint amp_tok = p;
            p++;
            bool is_mut = false;
            if (p < e && tokens[p].kind == TOK_KW_MUT) {
                is_mut = true;
                p++;
            }
            bool is_reborrow = false;
            if (p < e && tokens[p].kind == TOK_STAR) {
                is_reborrow = true;
                p++;
            }
            if (p < e && (tokens[p].kind == TOK_IDENT || bck_is_self_val(tokens[p]))) {
                uint h = bck_is_self_val(tokens[p]) ? BCK_HASH_SELF : tokens[p].data;
                uint v = bck_lookup_var(ctx, facts.num_vars, h);
                p++;
                if (v < BCK_MAX_VARS) {
                    ulong vbit = 1UL << v;
                    facts.pt_use[pt] |= vbit;
                    if (!is_reborrow) {
                        if (is_mut) {
                            facts.pt_borrow_mut[pt] |= vbit;
                        } else {
                            facts.pt_borrow_imm[pt] |= vbit;
                        }
                        // Check call-argument borrow overlap (`foo(&mut x, &mut x)`, `foo(&x, &mut x)`)
                        if (call_sp > 0u) {
                            uint ci = call_sp - 1u;
                            if (is_mut) {
                                ulong conflict = (call_stack[ci].arg_mut_mask
                                    | call_stack[ci].arg_imm_mask
                                    | call_stack[ci].arg_use_mask
                                    | call_stack[ci].arg_move_mask) & vbit;
                                if (conflict != 0UL) {
                                    facts.pt_ret_info[pt] |= BCK_RET_IMMEDIATE_CONFLICT;
                                }
                                call_stack[ci].arg_mut_mask |= vbit;
                            } else {
                                ulong conflict = (call_stack[ci].arg_mut_mask
                                    | call_stack[ci].arg_move_mask) & vbit;
                                if (conflict != 0UL) {
                                    facts.pt_ret_info[pt] |= BCK_RET_IMMEDIATE_CONFLICT;
                                }
                                call_stack[ci].arg_imm_mask |= vbit;
                            }
                            // If callee is known to return a reference bound to `target_var`,
                            // attach this loan to `target_var`!
                            uint prop_tgt = call_stack[ci].propagate_ref_target;
                            if (prop_tgt < BCK_MAX_VARS) {
                                bool is_local = ((facts.var_is_param_ref_mask & vbit) == 0UL);
                                uint lid = bck_alloc_loan(facts, v, is_mut, is_local, amp_tok);
                                if (lid != BCK_INVALID_U32) {
                                    facts.pt_loan_issued[pt] |= (1u << lid);
                                    facts.var_init_loans[prop_tgt] |= (1u << lid);
                                    facts.var_is_ref_mask |= (1UL << prop_tgt);
                                }
                            }
                        }
                    }
                }
                // Skip trailing `.field` accesses on borrowed place
                for (uint fstep = 0u; fstep < 8u; fstep++) {
                    if (p + 1u < e && tokens[p].kind == TOK_DOT && tokens[p + 1u].kind == TOK_IDENT) {
                        p += 2u;
                    } else {
                        break;
                    }
                }
            }
            expect_value = false;
            next_is_deref = false;
            continue;
        }

        // Macro call `ident!(...)` or `ident![...]`
        if (k == TOK_IDENT && p + 1u < e && tokens[p + 1u].kind == TOK_BANG) {
            uint mac_hash = tok.data;
            bool is_borr_mac = bck_is_borrow_macro_hash(mac_hash);
            p += 2u;
            if (p < e && (tokens[p].kind == TOK_LPAREN || tokens[p].kind == TOK_LBRACKET)) {
                if (tokens[p].kind == TOK_LPAREN) {
                    paren_depth++;
                    if (call_sp < BCK_MAX_CALL_DEPTH) {
                        call_stack[call_sp].arg_imm_mask = 0UL;
                        call_stack[call_sp].arg_mut_mask = 0UL;
                        call_stack[call_sp].arg_use_mask = 0UL;
                        call_stack[call_sp].arg_move_mask = 0UL;
                        call_stack[call_sp].paren_depth = paren_depth;
                        call_stack[call_sp].is_borrow_macro = is_borr_mac ? 1u : 0u;
                        call_stack[call_sp].propagate_ref_target = BCK_NO_VAR;
                        call_stack[call_sp].pad0 = 0u;
                        call_sp++;
                    }
                }
                p++;
            }
            expect_value = true;
            next_is_deref = false;
            continue;
        }

        // Path expression `Type::Variant` / `Type::method(...)` / `func::<T>(...)`
        if ((k == TOK_IDENT || bck_is_self_ty(tok)) && p + 1u < e && tokens[p + 1u].kind == TOK_COLON_COLON) {
            uint last_name = tok.data;
            p++;
            for (uint seg = 0u; seg < 6u; seg++) {
                if (p < e && tokens[p].kind == TOK_COLON_COLON) {
                    p++;
                    if (p < e && tokens[p].kind == TOK_LT) {
                        p = bck_skip_angles(tokens, p, e);
                    } else if (p < e && tokens[p].kind == TOK_IDENT) {
                        last_name = tokens[p].data;
                        p++;
                    }
                } else {
                    break;
                }
            }
            if (p < e && tokens[p].kind == TOK_LBRACE) {
                brace_depth_rel++;
                struct_brace_mask |= (1UL << (brace_depth_rel & 63u));
                at_struct_field_pos = true;
                expect_value = true;
                p++;
            } else if (p < e && tokens[p].kind == TOK_LPAREN) {
                paren_depth++;
                if (call_sp < BCK_MAX_CALL_DEPTH) {
                    uint prop_tgt = BCK_NO_VAR;
                    if (target_var < BCK_MAX_VARS && paren_depth == 1u) {
                        bool tgt_is_ref = (facts.var_is_ref_mask & (1UL << target_var)) != 0UL;
                        if (tgt_is_ref || bck_hashmap_lookup(fn_ret_hashes, fn_ret_kinds, fn_ret_mask, last_name) == BCK_FNRET_REF) {
                            prop_tgt = target_var;
                        }
                    }
                    call_stack[call_sp].arg_imm_mask = 0UL;
                    call_stack[call_sp].arg_mut_mask = 0UL;
                    call_stack[call_sp].arg_use_mask = 0UL;
                    call_stack[call_sp].arg_move_mask = 0UL;
                    call_stack[call_sp].paren_depth = paren_depth;
                    call_stack[call_sp].is_borrow_macro = 0u;
                    call_stack[call_sp].propagate_ref_target = prop_tgt;
                    call_stack[call_sp].pad0 = 0u;
                    call_sp++;
                }
                expect_value = true;
                p++;
            } else {
                expect_value = false;
            }
            next_is_deref = false;
            continue;
        }

        // Struct literal `Point { x: 1, y: 2 }`
        if ((k == TOK_IDENT || bck_is_self_ty(tok)) && p + 1u < e && tokens[p + 1u].kind == TOK_LBRACE) {
            p += 2u;
            brace_depth_rel++;
            struct_brace_mask |= (1UL << (brace_depth_rel & 63u));
            at_struct_field_pos = true;
            expect_value = true;
            next_is_deref = false;
            continue;
        }

        // Direct function call `foo(args...)`
        if (k == TOK_IDENT && p + 1u < e && tokens[p + 1u].kind == TOK_LPAREN) {
            uint fn_hash = tok.data;
            p += 2u;
            paren_depth++;
            if (call_sp < BCK_MAX_CALL_DEPTH) {
                uint prop_tgt = BCK_NO_VAR;
                if (target_var < BCK_MAX_VARS && paren_depth == 1u) {
                    bool tgt_is_ref = (facts.var_is_ref_mask & (1UL << target_var)) != 0UL;
                    if (tgt_is_ref || bck_hashmap_lookup(fn_ret_hashes, fn_ret_kinds, fn_ret_mask, fn_hash) == BCK_FNRET_REF) {
                        prop_tgt = target_var;
                    }
                }
                call_stack[call_sp].arg_imm_mask = 0UL;
                call_stack[call_sp].arg_mut_mask = 0UL;
                call_stack[call_sp].arg_use_mask = 0UL;
                call_stack[call_sp].arg_move_mask = 0UL;
                call_stack[call_sp].paren_depth = paren_depth;
                call_stack[call_sp].is_borrow_macro = (fn_hash == BCK_HASH_ERIS_WRITE_I64 || fn_hash == BCK_HASH_ERIS_FMT_PUSH) ? 1u : 0u;
                call_stack[call_sp].propagate_ref_target = prop_tgt;
                call_stack[call_sp].pad0 = 0u;
                call_sp++;
            }
            expect_value = true;
            next_is_deref = false;
            continue;
        }

        // Identifier or `self`: variable access, field access, indexing, or method call
        if (k == TOK_IDENT || bck_is_self_val(tok)) {
            uint h = bck_is_self_val(tok) ? BCK_HASH_SELF : tok.data;
            uint v = bck_lookup_var(ctx, facts.num_vars, h);
            p++;
            bool followed_by_dot = (p < e && tokens[p].kind == TOK_DOT);
            bool followed_by_idx = (p < e && tokens[p].kind == TOK_LBRACKET);

            if (v < BCK_MAX_VARS) {
                ulong vbit = 1UL << v;
                facts.pt_use[pt] |= vbit;

                // Check if this is a direct method call `v.method(...)`
                bool is_direct_method = followed_by_dot && (p + 2u < e)
                    && tokens[p + 1u].kind == TOK_IDENT
                    && (tokens[p + 2u].kind == TOK_LPAREN || tokens[p + 2u].kind == TOK_COLON_COLON);

                if (is_direct_method) {
                    uint mhash = tokens[p + 1u].data;
                    uint recv = bck_hashmap_lookup(method_hashes, method_kinds, method_mask, mhash);
                    if (recv == BCK_RECV_NONE && bck_is_mutating_std_method(mhash)) {
                        recv = BCK_RECV_MUT_REF;
                    }
                    if (recv == BCK_RECV_MUT_REF) {
                        bool v_is_ref = (facts.var_is_ref_mask & vbit) != 0UL;
                        if (v_is_ref) {
                            if ((facts.var_is_mut_ref_mask & vbit) == 0UL) {
                                facts.pt_ret_info[pt] |= BCK_RET_IMMEDIATE_CONFLICT;
                            }
                        } else {
                            facts.pt_borrow_mut[pt] |= vbit;
                            facts.pt_mutated[pt] |= vbit;
                        }
                    } else if (recv == BCK_RECV_VALUE) {
                        if ((facts.var_is_move_mask & vbit) != 0UL) {
                            if ((expr_moved_mask & vbit) != 0UL) {
                                facts.pt_ret_info[pt] |= BCK_RET_IMMEDIATE_UAM;
                            }
                            facts.pt_moved[pt] |= vbit;
                            expr_moved_mask |= vbit;
                        }
                    } else {
                        facts.pt_borrow_imm[pt] |= vbit;
                    }
                    // Advance past `.method` (and optional `::<...>`) to `(`
                    p += 2u;
                    if (p + 1u < e && tokens[p].kind == TOK_COLON_COLON && tokens[p + 1u].kind == TOK_LT) {
                        p = bck_skip_angles(tokens, p + 1u, e);
                    }
                    if (p < e && tokens[p].kind == TOK_LPAREN) {
                        paren_depth++;
                        if (call_sp < BCK_MAX_CALL_DEPTH) {
                            call_stack[call_sp].arg_imm_mask = 0UL;
                            call_stack[call_sp].arg_mut_mask = 0UL;
                            call_stack[call_sp].arg_use_mask = 0UL;
                            call_stack[call_sp].arg_move_mask = 0UL;
                            call_stack[call_sp].paren_depth = paren_depth;
                            call_stack[call_sp].is_borrow_macro = 0u;
                            call_stack[call_sp].propagate_ref_target = BCK_NO_VAR;
                            call_stack[call_sp].pad0 = 0u;
                            call_sp++;
                        }
                        p++;
                        expect_value = true;
                        next_is_deref = false;
                        continue;
                    }
                } else if (followed_by_dot || followed_by_idx || next_is_deref ||
                           (p < e && (tokens[p].kind == TOK_EQ_EQ || tokens[p].kind == TOK_BANG_EQ)) ||
                           (p >= 2u && (tokens[p - 2u].kind == TOK_EQ_EQ || tokens[p - 2u].kind == TOK_BANG_EQ))) {
                    // Field read `p.x`, array index `a[i]`, deref `*r`, or `==`/`!=` (`PartialEq` borrows): does NOT move `v`!
                    if (call_sp > 0u) {
                        uint ci = call_sp - 1u;
                        if ((call_stack[ci].arg_mut_mask & vbit) != 0UL) {
                            facts.pt_ret_info[pt] |= BCK_RET_IMMEDIATE_CONFLICT;
                        }
                        call_stack[ci].arg_use_mask |= vbit;
                    }
                } else {
                    // Bare variable read or by-value move!
                    bool in_borr_macro = (call_sp > 0u && call_stack[call_sp - 1u].is_borrow_macro != 0u);
                    if ((facts.var_is_move_mask & vbit) != 0UL && !in_borr_macro) {
                        if ((expr_moved_mask & vbit) != 0UL) {
                            facts.pt_ret_info[pt] |= BCK_RET_IMMEDIATE_UAM;
                        }
                        facts.pt_moved[pt] |= vbit;
                        expr_moved_mask |= vbit;
                        if (call_sp > 0u) {
                            uint ci = call_sp - 1u;
                            if (((call_stack[ci].arg_imm_mask | call_stack[ci].arg_mut_mask) & vbit) != 0UL) {
                                facts.pt_ret_info[pt] |= BCK_RET_IMMEDIATE_CONFLICT;
                            }
                            call_stack[ci].arg_move_mask |= vbit;
                        }
                    } else if (call_sp > 0u) {
                        uint ci = call_sp - 1u;
                        if ((call_stack[ci].arg_mut_mask & vbit) != 0UL) {
                            facts.pt_ret_info[pt] |= BCK_RET_IMMEDIATE_CONFLICT;
                        }
                        call_stack[ci].arg_use_mask |= vbit;
                        // Passing a ref variable `r` to a ref-returning function propagates `r`'s origin!
                        if ((facts.var_is_ref_mask & vbit) != 0UL) {
                            uint prop_tgt = call_stack[ci].propagate_ref_target;
                            if (prop_tgt < BCK_MAX_VARS) {
                                bck_add_subset(facts, v, prop_tgt);
                            }
                        }
                    }
                }
            }

            // Skip chained `.field` / `.0` accesses so field names aren't confused with locals!
            bool opened_call = false;
            for (uint fstep = 0u; fstep < 8u; fstep++) {
                if (p < e && tokens[p].kind == TOK_DOT) {
                    if (p + 2u < e && tokens[p + 1u].kind == TOK_IDENT && tokens[p + 2u].kind == TOK_LPAREN) {
                        // Chained method call `a.b.foo(...)`
                        p += 3u;
                        paren_depth++;
                        if (call_sp < BCK_MAX_CALL_DEPTH) {
                            call_stack[call_sp].arg_imm_mask = 0UL;
                            call_stack[call_sp].arg_mut_mask = 0UL;
                            call_stack[call_sp].arg_use_mask = 0UL;
                            call_stack[call_sp].arg_move_mask = 0UL;
                            call_stack[call_sp].paren_depth = paren_depth;
                            call_stack[call_sp].is_borrow_macro = 0u;
                            call_stack[call_sp].propagate_ref_target = BCK_NO_VAR;
                            call_stack[call_sp].pad0 = 0u;
                            call_sp++;
                        }
                        opened_call = true;
                        break;
                    } else if (p + 1u < e && (tokens[p + 1u].kind == TOK_IDENT || tokens[p + 1u].kind == TOK_INT)) {
                        p += 2u;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            expect_value = opened_call;
            next_is_deref = false;
            continue;
        }

        // Any trailing `.field` (e.g. after `a[i].x` or `foo().x`)
        if (k == TOK_DOT) {
            if (p + 1u < e && (tokens[p + 1u].kind == TOK_IDENT || tokens[p + 1u].kind == TOK_INT)) {
                if (p + 2u < e && tokens[p + 1u].kind == TOK_IDENT && tokens[p + 2u].kind == TOK_LPAREN) {
                    p += 3u;
                    paren_depth++;
                    if (call_sp < BCK_MAX_CALL_DEPTH) {
                        call_stack[call_sp].arg_imm_mask = 0UL;
                        call_stack[call_sp].arg_mut_mask = 0UL;
                        call_stack[call_sp].arg_use_mask = 0UL;
                        call_stack[call_sp].arg_move_mask = 0UL;
                        call_stack[call_sp].paren_depth = paren_depth;
                        call_stack[call_sp].is_borrow_macro = 0u;
                        call_stack[call_sp].propagate_ref_target = BCK_NO_VAR;
                        call_stack[call_sp].pad0 = 0u;
                        call_sp++;
                    }
                    expect_value = true;
                } else {
                    p += 2u;
                    expect_value = false;
                }
            } else {
                p++;
                expect_value = false;
            }
            next_is_deref = false;
            continue;
        }

        // Literals
        if (k == TOK_INT || k == TOK_STRING || k == TOK_CHAR || (k >= TOK_FLOAT && k <= TOK_INT_I32)
            || k == TOK_KW_TRUE || k == TOK_KW_FALSE) {
            expect_value = false;
            next_is_deref = false;
            p++;
            continue;
        }

        // Operators / other punctuation
        expect_value = true;
        next_is_deref = false;
        p++;
        if (p <= guard) p = guard + 1u;
    }
}

// Helper: find innermost loop frame on control stack (strictly forward scan!)
inline uint bck_find_innermost_loop(thread const BckExtractCtx& ctx) {
    uint found = BCK_INVALID_U32;
    for (uint i = 0u; i < ctx.ctrl_sp; i++) {
        if (ctx.ctrl[i].kind == BCK_CTRL_LOOP) {
            found = i;
        }
    }
    return found;
}

// ============================================================================
// Stage B0: Parallel Item Discovery, Non-Copy Type Registration & Fn Spans
// ============================================================================

kernel void bck_brace_depth_deltas(
    device const Token* tokens     BCK_BUF(0),
    device uint*        deltas     BCK_BUF(1),
    constant uint&      num_tokens BCK_BUF(2),
    uint gid BCK_GID
) {
    if (gid >= num_tokens) return;
    uint k = tokens[gid].kind;
    deltas[gid] = (k == TOK_LBRACE) ? 1u : ((k == TOK_RBRACE) ? 0xFFFFFFFFu : 0u);
}

// Marks top-level `struct`/`enum` (separated into non-Copy vs explicit `#[derive(Copy)]`)
// and top-level / `impl` `fn` definitions (brace_depth == 0 or 1).
kernel void bck_mark_items(
    device const Token* tokens        BCK_BUF(0),
    device const uint*  brace_depth   BCK_BUF(1),
    device uint*        noncopy_flags BCK_BUF(2),
    device uint*        copy_flags    BCK_BUF(3),
    device uint*        fn_flags      BCK_BUF(4),
    constant uint&      num_tokens    BCK_BUF(5),
    uint gid BCK_GID
) {
    if (gid >= num_tokens) return;
    uint k = tokens[gid].kind;
    uint d = brace_depth[gid];

    uint is_nc = 0u;
    uint is_cp = 0u;
    if ((k == TOK_KW_STRUCT || k == TOK_KW_ENUM) && d == 0u) {
        // Check up to 24 preceding tokens (strictly forward loop!) for `#[derive(...Copy...)]`
        bool has_copy_derive = false;
        uint win_start = (gid > 24u) ? (gid - 24u) : 0u;
        bool in_attr = false;
        bool in_derive = false;
        for (uint p = win_start; p < gid; p++) {
            uint pk = tokens[p].kind;
            if (pk == TOK_HASH && p + 1u < gid && tokens[p + 1u].kind == TOK_LBRACKET) {
                in_attr = true;
                in_derive = false;
            } else if (pk == TOK_RBRACKET) {
                in_attr = false;
                in_derive = false;
            } else if (pk == TOK_RBRACE || pk == TOK_SEMI) {
                // Previous item ended before this attribute window
                has_copy_derive = false;
                in_attr = false;
                in_derive = false;
            } else if (in_attr && pk == TOK_IDENT && tokens[p].data == BCK_HASH_DERIVE) {
                in_derive = true;
            } else if (in_derive && pk == TOK_IDENT && tokens[p].data == BCK_HASH_COPY) {
                has_copy_derive = true;
            }
        }
        if (has_copy_derive) {
            is_cp = 1u;
        } else {
            is_nc = 1u;
        }
    }

    noncopy_flags[gid] = is_nc;
    copy_flags[gid]    = is_cp;
    fn_flags[gid]      = (k == TOK_KW_FN && (d == 0u || d == 1u)) ? 1u : 0u;
}

kernel void bck_scatter_u32(
    device const uint* flags    BCK_BUF(0),
    device const uint* indices  BCK_BUF(1),
    device uint*       out_toks BCK_BUF(2),
    constant uint&     n        BCK_BUF(3),
    uint gid BCK_GID
) {
    if (gid >= n) return;
    if (flags[gid] != 0u) {
        out_toks[indices[gid]] = gid;
    }
}

kernel void bck_register_noncopy_types(
    device const Token* tokens         BCK_BUF(0),
    device const uint*  type_toks      BCK_BUF(1),
    device atomic_uint* type_hashes    BCK_BUF(2),
    constant uint&      num_types      BCK_BUF(3),
    constant uint&      table_mask     BCK_BUF(4),
    constant uint&      num_tokens     BCK_BUF(5),
    device const uint*  exclude_hashes BCK_BUF(6),
    constant uint&      exclude_mask   BCK_BUF(7),
    uint gid BCK_GID
) {
    if (gid >= num_types) return;
    uint kw_tok = type_toks[gid];
    if (kw_tok + 1u < num_tokens && tokens[kw_tok + 1u].kind == TOK_IDENT) {
        uint h = tokens[kw_tok + 1u].data;
        if (exclude_mask != 0u && bck_hashset_contains(exclude_hashes, exclude_mask, h)) {
            return;
        }
        bck_hashset_insert(type_hashes, table_mask, h);
    }
}

kernel void bck_extract_fn_spans(
    device const Token* tokens         BCK_BUF(0),
    device const uint*  brace_depth    BCK_BUF(1),
    device const uint*  fn_start_toks  BCK_BUF(2),
    device BckFnSpan*   fn_spans       BCK_BUF(3),
    device atomic_uint* method_hashes  BCK_BUF(4),
    device atomic_uint* method_kinds   BCK_BUF(5),
    device atomic_uint* fn_ret_hashes  BCK_BUF(6),
    device atomic_uint* fn_ret_kinds   BCK_BUF(7),
    device const uint*  noncopy_hashes BCK_BUF(8),
    constant BckParams& params         BCK_BUF(9),
    uint gid BCK_GID
) {
    if (gid >= params.num_fns) return;
    uint num_tokens = params.num_tokens;
    uint start = fn_start_toks[gid];
    uint base_depth = brace_depth[start];

    BckFnSpan sp;
    sp.start_tok = start;
    sp.end_tok   = start;
    sp.body_tok  = BCK_INVALID_U32;
    sp.name_tok  = start;
    sp.name_hash = 0u;
    sp.flags     = (base_depth == 1u) ? BCK_FN_IS_METHOD : 0u;
    sp.pad0      = 0u;
    sp.pad1      = 0u;

    uint p = start + 1u;
    if (p < num_tokens && tokens[p].kind == TOK_IDENT) {
        sp.name_tok = p;
        sp.name_hash = tokens[p].data;
        p++;
    } else {
        sp.flags |= BCK_FN_SKIPPED;
        fn_spans[gid] = sp;
        return;
    }

    // Skip optional generic parameter list `<...>`
    if (p < num_tokens && tokens[p].kind == TOK_LT) {
        p = bck_skip_angles(tokens, p, num_tokens);
    }

    // Inspect parameter list `(...)` to detect `impl` method receiver kind
    if (p < num_tokens && tokens[p].kind == TOK_LPAREN) {
        uint rp = bck_skip_balanced(tokens, p, num_tokens, TOK_LPAREN, TOK_RPAREN);
        if (base_depth == 1u && p + 1u < rp) {
            uint q = p + 1u;
            uint recv_kind = BCK_RECV_NONE;
            if (tokens[q].kind == TOK_AMP) {
                q++;
                if (q < rp && tokens[q].kind == TOK_APOSTROPHE) {
                    q++;
                    if (q < rp && tokens[q].kind == TOK_IDENT) q++;
                }
                if (q < rp && tokens[q].kind == TOK_KW_MUT) {
                    q++;
                    if (q < rp && bck_is_self_val(tokens[q])) {
                        recv_kind = BCK_RECV_MUT_REF;
                    }
                } else if (q < rp && bck_is_self_val(tokens[q])) {
                    recv_kind = BCK_RECV_REF;
                }
            } else if (tokens[q].kind == TOK_KW_MUT) {
                if (q + 1u < rp && bck_is_self_val(tokens[q + 1u])) {
                    recv_kind = BCK_RECV_VALUE;
                }
            } else if (bck_is_self_val(tokens[q])) {
                recv_kind = BCK_RECV_VALUE;
            }
            if (recv_kind != BCK_RECV_NONE) {
                bck_hashmap_insert(method_hashes, method_kinds, params.method_mask, sp.name_hash, recv_kind);
            }
        }
        p = rp;
    }

    // Detect return type (`-> &...` or `-> NonCopy`) and locate body `{` (or `;` for trait declaration)
    bool found_body = false;
    for (uint step = 0u; step < 512u; step++) {
        if (p >= num_tokens) break;
        uint k = tokens[p].kind;
        if (k == TOK_ARROW && p + 1u < num_tokens) {
            uint rpos = p + 1u;
            uint rflags = bck_parse_type_flags(tokens, rpos, num_tokens, noncopy_hashes, params.noncopy_mask);
            if ((rflags & BCK_TY_IS_REF) != 0u) {
                sp.flags |= BCK_FN_RETURNS_REF;
                bck_hashmap_insert(fn_ret_hashes, fn_ret_kinds, params.ref_fn_mask, sp.name_hash, BCK_FNRET_REF);
            } else if ((rflags & BCK_TY_IS_MOVE) != 0u) {
                bck_hashmap_insert(fn_ret_hashes, fn_ret_kinds, params.ref_fn_mask, sp.name_hash, BCK_FNRET_MOVE);
            }
            p = (rpos > p) ? rpos : (p + 1u);
            continue;
        } else if (k == TOK_LBRACE) {
            sp.body_tok = p;
            found_body = true;
            break;
        } else if (k == TOK_SEMI) {
            sp.flags |= BCK_FN_SKIPPED;
            fn_spans[gid] = sp;
            return;
        }
        p++;
    }

    if (!found_body) {
        sp.flags |= BCK_FN_SKIPPED;
        fn_spans[gid] = sp;
        return;
    }

    // Locate matching closing `}` of function body using exclusive `brace_depth`
    uint end_tok = num_tokens - 1u;
    for (uint q = sp.body_tok + 1u; q < num_tokens; q++) {
        if (tokens[q].kind == TOK_RBRACE && brace_depth[q] == base_depth + 1u) {
            end_tok = q;
            break;
        }
    }
    sp.end_tok = end_tok;
    fn_spans[gid] = sp;
}

// ============================================================================
// Pass B1: Parallel CFG Construction & Polonius Datalog Fact Extraction
// ============================================================================

__attribute__((noinline))
static void bck_extract_single_fn(
    device const Token* tokens,
    BckFnSpan           span,
    device const uint*  noncopy_hashes,
    uint                noncopy_mask,
    device const uint*  copy_hashes,
    uint                copy_mask,
    device const uint*  method_hashes,
    device const uint*  method_kinds,
    uint                method_mask,
    device const uint*  fn_ret_hashes,
    device const uint*  fn_ret_kinds,
    uint                fn_ret_mask,
    device BckFnFacts&  facts
) {
    // Zero-initialize `facts` cleanly using strictly forward loops
    for (uint i = 0u; i < BCK_MAX_POINTS; i++) {
        facts.pt_use[i]        = 0UL;
        facts.pt_def[i]        = 0UL;
        facts.pt_mutated[i]    = 0UL;
        facts.pt_moved[i]      = 0UL;
        facts.pt_reinit[i]     = 0UL;
        facts.pt_borrow_imm[i] = 0UL;
        facts.pt_borrow_mut[i] = 0UL;
        facts.pt_loan_issued[i]= 0u;
        facts.pt_tok[i]        = span.start_tok;
        facts.pt_ret_info[i]   = BCK_NO_VAR;
    }
    for (uint i = 0u; i < BCK_MAX_LOANS; i++) {
        facts.loan_var[i] = BCK_NO_VAR;
        facts.loan_tok[i] = span.start_tok;
    }
    for (uint i = 0u; i < BCK_MAX_VARS; i++) {
        facts.var_init_loans[i] = 0u;
    }
    facts.var_is_move_mask      = 0UL;
    facts.var_is_param_ref_mask = 0UL;
    facts.var_is_ref_mask       = 0UL;
    facts.var_is_mut_ref_mask   = 0UL;
    facts.loan_mut_mask         = 0u;
    facts.loan_local_mask       = 0u;
    facts.num_points            = 0u;
    facts.num_vars              = 0u;
    facts.num_loans             = 0u;
    facts.num_edges             = 0u;
    facts.num_subsets           = 0u;
    facts.fn_flags              = span.flags;
    facts.early_err_code        = ERR_NONE;
    facts.early_err_tok         = span.start_tok;

    if ((span.flags & BCK_FN_SKIPPED) != 0u || span.body_tok == BCK_INVALID_U32 || span.end_tok <= span.body_tok) {
        return;
    }

    BckExtractCtx ctx;
    for (uint i = 0u; i < BCK_MAX_VARS; i++) {
        ctx.var_hashes[i] = 0u;
        ctx.var_scopes[i] = 0u;
    }
    ctx.var_active_mask = 0UL;
    ctx.scope_depth     = 0u;
    ctx.cur_pt          = BCK_NO_PT;
    ctx.ctrl_sp         = 0u;
    ctx.pad0            = 0u;

    // --- 1. Parse function parameters into scope 0 ---
    uint p = span.start_tok + 2u; // after `fn <name>`
    if (p < span.body_tok && tokens[p].kind == TOK_LT) {
        p = bck_skip_angles(tokens, p, span.body_tok);
    }
    if (p < span.body_tok && tokens[p].kind == TOK_LPAREN) {
        uint rp = bck_skip_balanced(tokens, p, span.body_tok, TOK_LPAREN, TOK_RPAREN);
        uint q = p + 1u;
        uint param_end = (rp > 0u) ? (rp - 1u) : rp;
        for (uint step = 0u; step < 64u; step++) {
            if (q >= param_end) break;
            uint q_guard = q;
            if (tokens[q].kind == TOK_COMMA) {
                q++;
                continue;
            }
            // Handle `&self` / `&mut self` / `mut self` / `self`
            if (tokens[q].kind == TOK_AMP) {
                q++;
                if (q < param_end && tokens[q].kind == TOK_APOSTROPHE) {
                    q++;
                    if (q < param_end && tokens[q].kind == TOK_IDENT) q++;
                }
                bool is_mut = false;
                if (q < param_end && tokens[q].kind == TOK_KW_MUT) {
                    is_mut = true;
                    q++;
                }
                if (q < param_end && bck_is_self_val(tokens[q])) {
                    uint sv = bck_declare_var(facts, ctx, BCK_HASH_SELF);
                    if (sv < BCK_MAX_VARS) {
                        ulong bit = 1UL << sv;
                        facts.var_is_ref_mask |= bit;
                        facts.var_is_param_ref_mask |= bit;
                        if (is_mut) facts.var_is_mut_ref_mask |= bit;
                    }
                    q++;
                }
                continue;
            }
            if (tokens[q].kind == TOK_KW_MUT) {
                q++;
            }
            if (q < param_end && bck_is_self_val(tokens[q])) {
                uint sv = bck_declare_var(facts, ctx, BCK_HASH_SELF);
                if (sv < BCK_MAX_VARS) {
                    facts.var_is_move_mask |= (1UL << sv);
                }
                q++;
                if (q < param_end && tokens[q].kind == TOK_COLON) {
                    q++;
                    uint tf = bck_parse_type_flags(tokens, q, param_end, noncopy_hashes, noncopy_mask);
                    if (sv < BCK_MAX_VARS && (tf & BCK_TY_IS_REF) != 0u) {
                        ulong bit = 1UL << sv;
                        facts.var_is_move_mask &= ~bit;
                        facts.var_is_ref_mask |= bit;
                        facts.var_is_param_ref_mask |= bit;
                        if ((tf & BCK_TY_IS_MUT_REF) != 0u) facts.var_is_mut_ref_mask |= bit;
                    }
                }
                continue;
            }
            if (q < param_end && tokens[q].kind == TOK_IDENT) {
                uint phash = tokens[q].data;
                uint pv = bck_declare_var(facts, ctx, phash);
                q++;
                if (q < param_end && tokens[q].kind == TOK_COLON) {
                    q++;
                    uint tf = bck_parse_type_flags(tokens, q, param_end, noncopy_hashes, noncopy_mask);
                    if (pv < BCK_MAX_VARS) {
                        ulong bit = 1UL << pv;
                        if ((tf & BCK_TY_IS_REF) != 0u) {
                            facts.var_is_ref_mask |= bit;
                            facts.var_is_param_ref_mask |= bit;
                            if ((tf & BCK_TY_IS_MUT_REF) != 0u) facts.var_is_mut_ref_mask |= bit;
                        } else if ((tf & BCK_TY_IS_MOVE) != 0u) {
                            facts.var_is_move_mask |= bit;
                        }
                    }
                }
                continue;
            }
            if (q <= q_guard) q = q_guard + 1u;
        }
    }

    // Create entry point `p0` defining all parameters
    uint entry_pt = bck_alloc_pt(facts, span.body_tok);
    for (uint v = 0u; v < facts.num_vars; v++) {
        facts.pt_def[entry_pt]    |= (1UL << v);
        facts.pt_reinit[entry_pt] |= (1UL << v);
    }
    ctx.cur_pt = entry_pt;

    // Push function body frame `{ ... }`
    ctx.scope_depth = 1u;
    bck_push_ctrl(ctx, BCK_CTRL_FN, BCK_NO_PT, BCK_NO_PT, BCK_NO_VAR, 0u, 1u);

    uint pos = span.body_tok + 1u;
    uint limit = span.end_tok + 1u;
    uint max_steps = (limit - pos) + 32u;

    // --- 2. Iterative Statement & CFG Extraction Loop ---
    for (uint step = 0u; step < max_steps; step++) {
        if (pos >= limit || ctx.ctrl_sp == 0u) break;
        uint guard = pos;
        uint k = tokens[pos].kind;
        uint top_idx = ctx.ctrl_sp - 1u;
        BckCtrlFrame top = ctx.ctrl[top_idx];

        // Skip stray semicolons
        if (k == TOK_SEMI) {
            pos++;
            continue;
        }

        // --- Closing brace `}`: pop control frame and wire CFG edges! ---
        if (k == TOK_RBRACE) {
            pos++;
            bck_pop_scope(ctx, facts.num_vars);
            ctx.ctrl_sp = ctx.ctrl_sp - 1u;

            if (top.kind == BCK_CTRL_FN) {
                break;
            } else if (top.kind == BCK_CTRL_BLOCK) {
                // Fallthrough stays at ctx.cur_pt
            } else if (top.kind == BCK_CTRL_IF_THEN) {
                if (ctx.cur_pt != BCK_NO_PT) {
                    bck_add_edge(facts, ctx.cur_pt, top.pt_b);
                }
                if (pos < limit && tokens[pos].kind == TOK_KW_ELSE) {
                    pos++;
                    if (pos < limit && tokens[pos].kind == TOK_KW_IF) {
                        // `else if cond2 { ... }`: chain from `cond_pt` into new `cond2_pt`, share `join_pt`!
                        uint if2_tok = pos;
                        pos++;
                        uint cond_start = pos;
                        uint cond_end = bck_find_cond_end(tokens, cond_start, limit, noncopy_hashes, noncopy_mask);
                        ctx.cur_pt = top.pt_a;
                        uint cond2_pt = bck_chain_pt(facts, ctx, if2_tok);
                        if (cond_start < cond_end && tokens[cond_start].kind == TOK_KW_LET) {
                            uint eq_p = cond_start + 1u;
                            for (uint es = 0u; es < (cond_end - cond_start); es++) {
                                if (eq_p >= cond_end || tokens[eq_p].kind == TOK_EQ) break;
                                eq_p++;
                            }
                            if (eq_p + 1u < cond_end) {
                                bck_scan_expr(tokens, eq_p + 1u, cond_end,
                                    noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                                    method_hashes, method_kinds, method_mask,
                                    fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                                    facts, ctx, cond2_pt, BCK_NO_VAR, false, false);
                            }
                        } else {
                            bck_scan_expr(tokens, cond_start, cond_end,
                                noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                                method_hashes, method_kinds, method_mask,
                                fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                                facts, ctx, cond2_pt, BCK_NO_VAR, false, false);
                        }
                        pos = cond_end;
                        if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                            pos++;
                            ctx.scope_depth++;
                            bck_push_ctrl(ctx, BCK_CTRL_IF_THEN, cond2_pt, top.pt_b,
                                top.assign_target, top.assign_flags, top.is_tail_ctx);
                        } else {
                            bck_add_edge(facts, cond2_pt, top.pt_b);
                            ctx.cur_pt = top.pt_b;
                        }
                    } else if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                        pos++;
                        ctx.cur_pt = top.pt_a; // false branch starts at `cond_pt`
                        ctx.scope_depth++;
                        bck_push_ctrl(ctx, BCK_CTRL_IF_ELSE, top.pt_a, top.pt_b,
                            top.assign_target, top.assign_flags, top.is_tail_ctx);
                    } else {
                        bck_add_edge(facts, top.pt_a, top.pt_b);
                        ctx.cur_pt = top.pt_b;
                    }
                } else {
                    // No `else`: false edge `cond_pt -> join_pt`
                    bck_add_edge(facts, top.pt_a, top.pt_b);
                    ctx.cur_pt = top.pt_b;
                }
            } else if (top.kind == BCK_CTRL_IF_ELSE) {
                if (ctx.cur_pt != BCK_NO_PT) {
                    bck_add_edge(facts, ctx.cur_pt, top.pt_b);
                }
                ctx.cur_pt = top.pt_b;
            } else if (top.kind == BCK_CTRL_LOOP) {
                // Back-edge from end of loop body -> loop header!
                if (ctx.cur_pt != BCK_NO_PT) {
                    bck_add_edge(facts, ctx.cur_pt, top.pt_a);
                }
                ctx.cur_pt = top.pt_b; // continue after loop at `exit_pt`
            } else if (top.kind == BCK_CTRL_MATCH_ARM) {
                if (ctx.cur_pt != BCK_NO_PT) {
                    bck_add_edge(facts, ctx.cur_pt, top.pt_b);
                }
                if (pos < limit && tokens[pos].kind == TOK_COMMA) pos++;
                ctx.cur_pt = top.pt_a;
            } else if (top.kind == BCK_CTRL_MATCH) {
                ctx.cur_pt = top.pt_b;
            }
            continue;
        }

        // --- Inside `match { ... }`: parse one arm `pat => body` ---
        if (top.kind == BCK_CTRL_MATCH) {
            ctx.cur_pt = top.pt_a; // every arm branches from `scrut_pt`
            uint pat_start = pos;
            uint arrow_pos = pos;
            uint pd = 0u;
            for (uint as = 0u; as < (limit - pos); as++) {
                if (arrow_pos >= limit) break;
                uint ak = tokens[arrow_pos].kind;
                if (ak == TOK_LPAREN) pd++;
                else if (ak == TOK_RPAREN && pd > 0u) pd = pd - 1u;
                else if (ak == TOK_FAT_ARROW && pd == 0u) break;
                else if (ak == TOK_RBRACE && pd == 0u) break;
                arrow_pos++;
            }
            if (arrow_pos >= limit || tokens[arrow_pos].kind != TOK_FAT_ARROW) {
                pos = (arrow_pos > guard) ? arrow_pos : (guard + 1u);
                continue;
            }
            ctx.scope_depth++;
            // Bind payload pattern variables inside `Variant(x, y)`
            uint arm_bind_pt = bck_chain_pt(facts, ctx, pat_start);
            bool in_pat_parens = false;
            for (uint pp = pat_start; pp < arrow_pos; pp++) {
                uint pk = tokens[pp].kind;
                if (pk == TOK_LPAREN) {
                    in_pat_parens = true;
                } else if (pk == TOK_RPAREN) {
                    in_pat_parens = false;
                } else if (in_pat_parens && pk == TOK_IDENT) {
                    uint bv = bck_declare_var(facts, ctx, tokens[pp].data);
                    if (bv < BCK_MAX_VARS && arm_bind_pt != BCK_NO_PT) {
                        facts.pt_def[arm_bind_pt]    |= (1UL << bv);
                        facts.pt_reinit[arm_bind_pt] |= (1UL << bv);
                    }
                }
            }
            pos = arrow_pos + 1u;
            if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                pos++;
                bck_push_ctrl(ctx, BCK_CTRL_MATCH_ARM, top.pt_a, top.pt_b,
                    top.assign_target, top.assign_flags, top.is_tail_ctx);
            } else {
                // Expression arm up to `,` or `}` at depth 0
                uint arm_start = pos;
                uint arm_end = pos;
                uint apd = 0u;
                uint abd = 0u;
                uint acd = 0u;
                for (uint es = 0u; es < (limit - pos); es++) {
                    if (arm_end >= limit) break;
                    uint ak = tokens[arm_end].kind;
                    if (ak == TOK_LPAREN) apd++;
                    else if (ak == TOK_RPAREN && apd > 0u) apd = apd - 1u;
                    else if (ak == TOK_LBRACKET) abd++;
                    else if (ak == TOK_RBRACKET && abd > 0u) abd = abd - 1u;
                    else if (ak == TOK_LBRACE) acd++;
                    else if (ak == TOK_RBRACE) {
                        if (acd == 0u && apd == 0u && abd == 0u) break;
                        if (acd > 0u) acd = acd - 1u;
                    } else if (ak == TOK_COMMA && apd == 0u && abd == 0u && acd == 0u) {
                        break;
                    }
                    arm_end++;
                }
                if (arm_start < arm_end) {
                    if (tokens[arm_start].kind == TOK_KW_RETURN) {
                        uint rpt = bck_chain_pt(facts, ctx, arm_start);
                        if (arm_start + 1u < arm_end) {
                            bck_scan_expr(tokens, arm_start + 1u, arm_end,
                                noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                                method_hashes, method_kinds, method_mask,
                                fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                                facts, ctx, rpt, BCK_NO_VAR, false, true);
                        }
                        ctx.cur_pt = BCK_NO_PT;
                    } else if (tokens[arm_start].kind == TOK_KW_BREAK) {
                        uint lidx = bck_find_innermost_loop(ctx);
                        if (lidx != BCK_INVALID_U32 && ctx.cur_pt != BCK_NO_PT) {
                            bck_add_edge(facts, ctx.cur_pt, ctx.ctrl[lidx].pt_b);
                        }
                        ctx.cur_pt = BCK_NO_PT;
                    } else if (tokens[arm_start].kind == TOK_KW_CONTINUE) {
                        uint lidx = bck_find_innermost_loop(ctx);
                        if (lidx != BCK_INVALID_U32 && ctx.cur_pt != BCK_NO_PT) {
                            bck_add_edge(facts, ctx.cur_pt, ctx.ctrl[lidx].pt_a);
                        }
                        ctx.cur_pt = BCK_NO_PT;
                    } else {
                        uint apt = bck_chain_pt(facts, ctx, arm_start);
                        bool arm_ret = (top.is_tail_ctx != 0u);
                        bool arm_let = (top.assign_flags & 1u) != 0u;
                        bck_scan_expr(tokens, arm_start, arm_end,
                            noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                            method_hashes, method_kinds, method_mask,
                            fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                            facts, ctx, apt, top.assign_target, arm_let, arm_ret);
                        if (top.assign_target < BCK_MAX_VARS && apt != BCK_NO_PT) {
                            ulong tbit = 1UL << top.assign_target;
                            facts.pt_def[apt]    |= tbit;
                            facts.pt_reinit[apt] |= tbit;
                            if ((top.assign_flags & 2u) != 0u) {
                                facts.pt_mutated[apt] |= tbit;
                            }
                        }
                        if (ctx.cur_pt != BCK_NO_PT) {
                            bck_add_edge(facts, ctx.cur_pt, top.pt_b);
                        }
                    }
                }
                bck_pop_scope(ctx, facts.num_vars);
                pos = arm_end;
                if (pos < limit && tokens[pos].kind == TOK_COMMA) pos++;
                ctx.cur_pt = top.pt_a;
            }
            continue;
        }

        // --- Skip nested item declarations inside a function body ---
        if (k == TOK_KW_FN || k == TOK_KW_STRUCT || k == TOK_KW_ENUM
            || k == TOK_KW_CONST || k == TOK_KW_TYPE || k == TOK_KW_USE
            || k == TOK_KW_MOD || k == TOK_KW_TRAIT || k == TOK_KW_IMPL || k == TOK_KW_PUB) {
            for (uint sk = 0u; sk < (limit - pos); sk++) {
                if (pos >= limit) break;
                uint skk = tokens[pos].kind;
                if (skk == TOK_SEMI) {
                    pos++;
                    break;
                }
                if (skk == TOK_LBRACE) {
                    pos = bck_skip_balanced(tokens, pos, limit, TOK_LBRACE, TOK_RBRACE);
                    break;
                }
                pos++;
            }
            continue;
        }

        // --- Labeled loop prefix `'label: loop/while/for` ---
        if (k == TOK_APOSTROPHE && pos + 2u < limit
            && tokens[pos + 1u].kind == TOK_IDENT
            && tokens[pos + 2u].kind == TOK_COLON) {
            pos += 3u;
            continue;
        }

        // --- Plain block `{ ... }` ---
        if (k == TOK_LBRACE) {
            uint blk_end = bck_skip_balanced(tokens, pos, limit, TOK_LBRACE, TOK_RBRACE);
            uint child_tail = (top.is_tail_ctx != 0u && blk_end < limit && tokens[blk_end].kind == TOK_RBRACE) ? 1u : 0u;
            uint child_tgt = (blk_end < limit && tokens[blk_end].kind == TOK_RBRACE) ? top.assign_target : BCK_NO_VAR;
            uint child_af  = (blk_end < limit && tokens[blk_end].kind == TOK_RBRACE) ? top.assign_flags : 0u;
            pos++;
            ctx.scope_depth++;
            bck_push_ctrl(ctx, BCK_CTRL_BLOCK, BCK_NO_PT, BCK_NO_PT, child_tgt, child_af, child_tail);
            continue;
        }

        // --- `if cond { ... } [else ...]` ---
        if (k == TOK_KW_IF) {
            uint if_tok = pos;
            uint child_tail = (top.is_tail_ctx != 0u
                && bck_is_tail_after_if(tokens, if_tok, limit, noncopy_hashes, noncopy_mask)) ? 1u : 0u;
            uint child_tgt = (child_tail != 0u) ? top.assign_target : BCK_NO_VAR;
            uint child_af  = (child_tail != 0u) ? top.assign_flags : 0u;
            pos++;
            uint cond_start = pos;
            uint cond_end = bck_find_cond_end(tokens, cond_start, limit, noncopy_hashes, noncopy_mask);
            uint cond_pt = bck_chain_pt(facts, ctx, if_tok);
            uint join_pt = bck_alloc_pt(facts, cond_end);

            uint pat_bind_v = BCK_NO_VAR;
            if (cond_start < cond_end && tokens[cond_start].kind == TOK_KW_LET) {
                uint eq_p = cond_start + 1u;
                for (uint es = 0u; es < (cond_end - cond_start); es++) {
                    if (eq_p >= cond_end || tokens[eq_p].kind == TOK_EQ) break;
                    eq_p++;
                }
                if (eq_p + 1u < cond_end) {
                    bck_scan_expr(tokens, eq_p + 1u, cond_end,
                        noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                        method_hashes, method_kinds, method_mask,
                        fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                        facts, ctx, cond_pt, BCK_NO_VAR, false, false);
                }
                // Remember bound ident inside `if let Some(v) = ...`
                for (uint pp = cond_start + 1u; pp < eq_p; pp++) {
                    if (tokens[pp].kind == TOK_LPAREN && pp + 1u < eq_p && tokens[pp + 1u].kind == TOK_IDENT) {
                        pat_bind_v = tokens[pp + 1u].data;
                        break;
                    }
                }
            } else {
                bck_scan_expr(tokens, cond_start, cond_end,
                    noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                    method_hashes, method_kinds, method_mask,
                    fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                    facts, ctx, cond_pt, BCK_NO_VAR, false, false);
            }
            pos = cond_end;
            if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                pos++;
                ctx.scope_depth++;
                if (pat_bind_v != BCK_NO_VAR) {
                    uint bv = bck_declare_var(facts, ctx, pat_bind_v);
                    if (bv < BCK_MAX_VARS) {
                        uint bp = bck_chain_pt(facts, ctx, cond_start);
                        if (bp != BCK_NO_PT) {
                            facts.pt_def[bp]    |= (1UL << bv);
                            facts.pt_reinit[bp] |= (1UL << bv);
                        }
                    }
                }
                bck_push_ctrl(ctx, BCK_CTRL_IF_THEN, cond_pt, join_pt, child_tgt, child_af, child_tail);
            } else {
                bck_add_edge(facts, cond_pt, join_pt);
                ctx.cur_pt = join_pt;
            }
            continue;
        }

        // --- `while cond { ... }` ---
        if (k == TOK_KW_WHILE) {
            uint wh_tok = pos;
            pos++;
            uint cond_start = pos;
            uint cond_end = bck_find_cond_end(tokens, cond_start, limit, noncopy_hashes, noncopy_mask);
            uint hdr_pt  = bck_chain_pt(facts, ctx, wh_tok);
            uint exit_pt = bck_alloc_pt(facts, cond_end);
            if (cond_start < cond_end && tokens[cond_start].kind == TOK_KW_LET) {
                uint eq_p = cond_start + 1u;
                for (uint es = 0u; es < (cond_end - cond_start); es++) {
                    if (eq_p >= cond_end || tokens[eq_p].kind == TOK_EQ) break;
                    eq_p++;
                }
                if (eq_p + 1u < cond_end) {
                    bck_scan_expr(tokens, eq_p + 1u, cond_end,
                        noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                        method_hashes, method_kinds, method_mask,
                        fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                        facts, ctx, hdr_pt, BCK_NO_VAR, false, false);
                }
            } else {
                bck_scan_expr(tokens, cond_start, cond_end,
                    noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                    method_hashes, method_kinds, method_mask,
                    fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                    facts, ctx, hdr_pt, BCK_NO_VAR, false, false);
            }
            bck_add_edge(facts, hdr_pt, exit_pt);
            pos = cond_end;
            if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                pos++;
                ctx.scope_depth++;
                bck_push_ctrl(ctx, BCK_CTRL_LOOP, hdr_pt, exit_pt, BCK_NO_VAR, 0u, 0u);
            } else {
                ctx.cur_pt = exit_pt;
            }
            continue;
        }

        // --- `loop { ... }` ---
        if (k == TOK_KW_LOOP) {
            uint lp_tok = pos;
            pos++;
            uint hdr_pt  = bck_chain_pt(facts, ctx, lp_tok);
            uint exit_pt = bck_alloc_pt(facts, lp_tok);
            if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                pos++;
                ctx.scope_depth++;
                bck_push_ctrl(ctx, BCK_CTRL_LOOP, hdr_pt, exit_pt, BCK_NO_VAR, 0u, 0u);
            } else {
                ctx.cur_pt = exit_pt;
            }
            continue;
        }

        // --- `for (i, x) / [&[mut]] ident in iter { ... }` ---
        if (k == TOK_KW_FOR) {
            uint for_tok = pos;
            pos++;
            uint var_hash = 0u;
            uint var_hash2 = 0u;
            if (pos < limit && tokens[pos].kind == TOK_LPAREN) {
                uint rp = bck_skip_balanced(tokens, pos, limit, TOK_LPAREN, TOK_RPAREN);
                for (uint q = pos + 1u; q < rp; q++) {
                    if (tokens[q].kind == TOK_IDENT) {
                        if (var_hash == 0u) var_hash = tokens[q].data;
                        else if (var_hash2 == 0u) var_hash2 = tokens[q].data;
                    }
                }
                pos = rp;
            } else {
                if (pos < limit && tokens[pos].kind == TOK_AMP) {
                    pos++;
                    if (pos < limit && tokens[pos].kind == TOK_KW_MUT) pos++;
                } else if (pos < limit && tokens[pos].kind == TOK_KW_MUT) {
                    pos++;
                }
                if (pos < limit && tokens[pos].kind == TOK_IDENT) {
                    var_hash = tokens[pos].data;
                    pos++;
                } else if (pos < limit && tokens[pos].kind == TOK_UNDERSCORE) {
                    pos++;
                }
            }
            if (pos < limit && tokens[pos].kind == TOK_KW_IN) {
                pos++;
            }
            uint iter_start = pos;
            uint iter_end = bck_find_cond_end(tokens, iter_start, limit, noncopy_hashes, noncopy_mask);
            uint iter_pt = bck_chain_pt(facts, ctx, for_tok);

            // If iterating over `&col` / `&mut col`, bind an anonymous ref kept alive in `hdr_pt`
            // so mutating `col` inside the loop body triggers `ERR_BORROW_CONFLICT`!
            uint iter_ref_var = BCK_NO_VAR;
            if (iter_start < iter_end && tokens[iter_start].kind == TOK_AMP) {
                iter_ref_var = bck_declare_var(facts, ctx, 0x10000000u ^ for_tok);
                if (iter_ref_var < BCK_MAX_VARS && iter_pt != BCK_NO_PT) {
                    facts.pt_def[iter_pt]    |= (1UL << iter_ref_var);
                    facts.pt_reinit[iter_pt] |= (1UL << iter_ref_var);
                }
            } else if (iter_start + 2u < iter_end &&
                       tokens[iter_start].kind == TOK_IDENT &&
                       tokens[iter_start + 1u].kind == TOK_DOT &&
                       tokens[iter_start + 2u].kind == TOK_IDENT) {
                uint mh = tokens[iter_start + 2u].data;
                bool is_mut_iter = (mh == BCK_HASH_ITER_MUT || mh == BCK_HASH_CHUNKS_MUT);
                bool is_imm_iter = (mh == BCK_HASH_ITER || mh == BCK_HASH_BYTES || mh == BCK_HASH_CHARS ||
                                    mh == BCK_HASH_LINES || mh == BCK_HASH_SPLIT_WHITESPACE ||
                                    mh == BCK_HASH_SPLIT || mh == BCK_HASH_WINDOWS || mh == BCK_HASH_CHUNKS);
                if ((is_mut_iter || is_imm_iter) && iter_pt != BCK_NO_PT) {
                    uint col_var = bck_lookup_var(ctx, facts.num_vars, tokens[iter_start].data);
                    if (col_var < BCK_MAX_VARS) {
                        iter_ref_var = bck_declare_var(facts, ctx, 0x10000000u ^ for_tok);
                        if (iter_ref_var < BCK_MAX_VARS) {
                            facts.pt_def[iter_pt]    |= (1UL << iter_ref_var);
                            facts.pt_reinit[iter_pt] |= (1UL << iter_ref_var);
                            ulong vbit = (1UL << col_var);
                            if (is_mut_iter) {
                                facts.pt_borrow_mut[iter_pt] |= vbit;
                            } else {
                                facts.pt_borrow_imm[iter_pt] |= vbit;
                            }
                            bool is_local = ((facts.var_is_param_ref_mask & vbit) == 0UL);
                            uint lid = bck_alloc_loan(facts, col_var, is_mut_iter, is_local, iter_start);
                            if (lid != BCK_INVALID_U32) {
                                facts.pt_loan_issued[iter_pt] |= (1u << lid);
                                facts.var_init_loans[iter_ref_var] |= (1u << lid);
                                facts.var_is_ref_mask |= (1UL << iter_ref_var);
                                if (is_mut_iter) {
                                    facts.var_is_mut_ref_mask |= (1UL << iter_ref_var);
                                }
                            }
                        }
                    }
                }
            }
            bck_scan_expr(tokens, iter_start, iter_end,
                noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                method_hashes, method_kinds, method_mask,
                fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                facts, ctx, iter_pt, iter_ref_var, true, false);

            uint hdr_pt  = bck_chain_pt(facts, ctx, for_tok);
            uint exit_pt = bck_alloc_pt(facts, iter_end);
            if (iter_ref_var < BCK_MAX_VARS && hdr_pt != BCK_NO_PT) {
                facts.pt_use[hdr_pt] |= (1UL << iter_ref_var);
            }
            bck_add_edge(facts, hdr_pt, exit_pt);
            pos = iter_end;
            if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                pos++;
                ctx.scope_depth++;
                if (var_hash != 0u) {
                    uint lv = bck_declare_var(facts, ctx, var_hash);
                    if (lv < BCK_MAX_VARS && hdr_pt != BCK_NO_PT) {
                        facts.pt_def[hdr_pt]    |= (1UL << lv);
                        facts.pt_reinit[hdr_pt] |= (1UL << lv);
                    }
                }
                if (var_hash2 != 0u) {
                    uint lv2 = bck_declare_var(facts, ctx, var_hash2);
                    if (lv2 < BCK_MAX_VARS && hdr_pt != BCK_NO_PT) {
                        facts.pt_def[hdr_pt]    |= (1UL << lv2);
                        facts.pt_reinit[hdr_pt] |= (1UL << lv2);
                    }
                }
                bck_push_ctrl(ctx, BCK_CTRL_LOOP, hdr_pt, exit_pt, BCK_NO_VAR, 0u, 0u);
            } else {
                ctx.cur_pt = exit_pt;
            }
            continue;
        }

        // --- `match scrutinee { ... }` ---
        if (k == TOK_KW_MATCH) {
            uint mt_tok = pos;
            pos++;
            uint sc_start = pos;
            uint sc_end = bck_find_cond_end(tokens, sc_start, limit, noncopy_hashes, noncopy_mask);
            uint scrut_pt = bck_chain_pt(facts, ctx, mt_tok);
            uint join_pt  = bck_alloc_pt(facts, sc_end);
            bck_scan_expr(tokens, sc_start, sc_end,
                noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                method_hashes, method_kinds, method_mask,
                fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                facts, ctx, scrut_pt, BCK_NO_VAR, false, false);
            pos = sc_end;
            if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                uint m_close = bck_skip_balanced(tokens, pos, limit, TOK_LBRACE, TOK_RBRACE);
                uint child_tail = (top.is_tail_ctx != 0u && m_close < limit && tokens[m_close].kind == TOK_RBRACE) ? 1u : 0u;
                uint child_tgt  = (child_tail != 0u) ? top.assign_target : BCK_NO_VAR;
                uint child_af   = (child_tail != 0u) ? top.assign_flags : 0u;
                pos++;
                ctx.scope_depth++;
                bck_push_ctrl(ctx, BCK_CTRL_MATCH, scrut_pt, join_pt, child_tgt, child_af, child_tail);
            } else {
                bck_add_edge(facts, scrut_pt, join_pt);
                ctx.cur_pt = join_pt;
            }
            continue;
        }

        // --- `break ['label] [expr];` ---
        if (k == TOK_KW_BREAK) {
            uint brk_tok = pos;
            pos++;
            if (pos + 1u < limit && tokens[pos].kind == TOK_APOSTROPHE && tokens[pos + 1u].kind == TOK_IDENT) {
                pos += 2u;
            }
            uint end_s = bck_find_stmt_end(tokens, pos, limit);
            if (pos < end_s) {
                uint bpt = bck_chain_pt(facts, ctx, brk_tok);
                bck_scan_expr(tokens, pos, end_s,
                    noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                    method_hashes, method_kinds, method_mask,
                    fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                    facts, ctx, bpt, BCK_NO_VAR, false, false);
            }
            uint lidx = bck_find_innermost_loop(ctx);
            if (lidx != BCK_INVALID_U32 && ctx.cur_pt != BCK_NO_PT) {
                bck_add_edge(facts, ctx.cur_pt, ctx.ctrl[lidx].pt_b);
            }
            ctx.cur_pt = BCK_NO_PT;
            pos = end_s;
            if (pos < limit && tokens[pos].kind == TOK_SEMI) pos++;
            continue;
        }

        // --- `continue ['label];` ---
        if (k == TOK_KW_CONTINUE) {
            pos++;
            if (pos + 1u < limit && tokens[pos].kind == TOK_APOSTROPHE && tokens[pos + 1u].kind == TOK_IDENT) {
                pos += 2u;
            }
            uint lidx = bck_find_innermost_loop(ctx);
            if (lidx != BCK_INVALID_U32 && ctx.cur_pt != BCK_NO_PT) {
                bck_add_edge(facts, ctx.cur_pt, ctx.ctrl[lidx].pt_a);
            }
            ctx.cur_pt = BCK_NO_PT;
            if (pos < limit && tokens[pos].kind == TOK_SEMI) pos++;
            continue;
        }

        // --- `return [expr];` ---
        if (k == TOK_KW_RETURN) {
            uint ret_tok = pos;
            pos++;
            if (pos + 2u < limit && tokens[pos].kind == TOK_APOSTROPHE
                && tokens[pos + 1u].kind == TOK_IDENT
                && tokens[pos + 2u].kind == TOK_COLON) {
                pos += 3u;
            }
            if (pos < limit && tokens[pos].kind == TOK_KW_LOOP) {
                uint lp_tok = pos;
                pos++;
                uint hdr_pt  = bck_chain_pt(facts, ctx, lp_tok);
                uint exit_pt = bck_alloc_pt(facts, lp_tok);
                if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                    pos++;
                    ctx.scope_depth++;
                    bck_push_ctrl(ctx, BCK_CTRL_LOOP, hdr_pt, exit_pt, BCK_NO_VAR, 0u, 0u);
                } else {
                    ctx.cur_pt = exit_pt;
                }
                continue;
            }
            if (pos < limit && tokens[pos].kind == TOK_KW_IF) {
                // `return if c { ... } else { ... };`
                uint if_tok = pos;
                pos++;
                uint cond_start = pos;
                uint cond_end = bck_find_cond_end(tokens, cond_start, limit, noncopy_hashes, noncopy_mask);
                uint cond_pt = bck_chain_pt(facts, ctx, if_tok);
                uint join_pt = bck_alloc_pt(facts, cond_end);
                bck_scan_expr(tokens, cond_start, cond_end,
                    noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                    method_hashes, method_kinds, method_mask,
                    fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                    facts, ctx, cond_pt, BCK_NO_VAR, false, false);
                pos = cond_end;
                if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                    pos++;
                    ctx.scope_depth++;
                    bck_push_ctrl(ctx, BCK_CTRL_IF_THEN, cond_pt, join_pt, BCK_NO_VAR, 4u, 1u);
                }
                continue;
            }
            uint end_s = bck_find_stmt_end(tokens, pos, limit);
            uint rpt = bck_chain_pt(facts, ctx, ret_tok);
            if (pos < end_s) {
                bck_scan_expr(tokens, pos, end_s,
                    noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                    method_hashes, method_kinds, method_mask,
                    fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                    facts, ctx, rpt, BCK_NO_VAR, false, true);
            }
            ctx.cur_pt = BCK_NO_PT;
            pos = end_s;
            if (pos < limit && tokens[pos].kind == TOK_SEMI) pos++;
            continue;
        }

        // --- `let [mut] pat [: Type] [= rhs];` ---
        if (k == TOK_KW_LET) {
            uint let_tok = pos;
            pos++;
            if (pos < limit && tokens[pos].kind == TOK_KW_MUT) {
                pos++;
            }
            uint var_id = BCK_NO_VAR;
            uint var_hash = 0u;
            bool is_wildcard = false;
            if (pos < limit && (tokens[pos].kind == TOK_IDENT || bck_is_self_ty(tokens[pos]))
                && pos + 1u < limit
                && (tokens[pos + 1u].kind == TOK_LBRACE || tokens[pos + 1u].kind == TOK_LPAREN)) {
                // Struct / tuple-struct destructuring `let Point { x, y: mut py, .. } = ...` or `let Color(r, g, _) = ...`
                bool is_braced = (tokens[pos + 1u].kind == TOK_LBRACE);
                uint close_tok = bck_skip_balanced(
                    tokens,
                    pos + 1u,
                    limit,
                    is_braced ? TOK_LBRACE : TOK_LPAREN,
                    is_braced ? TOK_RBRACE : TOK_RPAREN
                );
                uint tp = bck_chain_pt(facts, ctx, let_tok);
                for (uint q = pos + 2u; q < close_tok; q++) {
                    if (tokens[q].kind == TOK_IDENT) {
                        // In `{ field: pat }`, skip the field name immediately before `:`
                        if (is_braced && q + 1u < close_tok && tokens[q + 1u].kind == TOK_COLON) {
                            continue;
                        }
                        uint tv = bck_declare_var(facts, ctx, tokens[q].data);
                        if (tv < BCK_MAX_VARS && tp != BCK_NO_PT) {
                            facts.pt_def[tp]    |= (1UL << tv);
                            facts.pt_reinit[tp] |= (1UL << tv);
                        }
                    }
                }
                pos = close_tok;
                is_wildcard = true;
            } else if (pos < limit && tokens[pos].kind == TOK_IDENT) {
                var_hash = tokens[pos].data;
                pos++;
            } else if (pos < limit && tokens[pos].kind == TOK_UNDERSCORE) {
                is_wildcard = true;
                pos++;
            } else if (pos < limit && tokens[pos].kind == TOK_LPAREN) {
                // Simple tuple binding `let (a, b) = ...`
                uint rp = bck_skip_balanced(tokens, pos, limit, TOK_LPAREN, TOK_RPAREN);
                uint tp = bck_chain_pt(facts, ctx, let_tok);
                for (uint q = pos + 1u; q < rp; q++) {
                    if (tokens[q].kind == TOK_IDENT) {
                        uint tv = bck_declare_var(facts, ctx, tokens[q].data);
                        if (tv < BCK_MAX_VARS && tp != BCK_NO_PT) {
                            facts.pt_def[tp]    |= (1UL << tv);
                            facts.pt_reinit[tp] |= (1UL << tv);
                        }
                    }
                }
                pos = rp;
                is_wildcard = true;
            }

            uint ty_flags = 0u;
            if (pos < limit && tokens[pos].kind == TOK_COLON) {
                pos++;
                ty_flags = bck_parse_type_flags(tokens, pos, limit, noncopy_hashes, noncopy_mask);
            }

            if (pos < limit && tokens[pos].kind == TOK_EQ) {
                pos++;
                if (pos + 2u < limit && tokens[pos].kind == TOK_APOSTROPHE
                    && tokens[pos + 1u].kind == TOK_IDENT
                    && tokens[pos + 2u].kind == TOK_COLON) {
                    pos += 3u;
                }
                if (pos < limit && tokens[pos].kind == TOK_KW_LOOP) {
                    if (!is_wildcard && var_hash != 0u) {
                        var_id = bck_declare_var(facts, ctx, var_hash);
                        if (var_id < BCK_MAX_VARS) {
                            ulong vbit = 1UL << var_id;
                            if ((ty_flags & BCK_TY_IS_REF) != 0u) {
                                facts.var_is_ref_mask |= vbit;
                                if ((ty_flags & BCK_TY_IS_MUT_REF) != 0u) facts.var_is_mut_ref_mask |= vbit;
                            } else if ((ty_flags & BCK_TY_IS_MOVE) != 0u) {
                                facts.var_is_move_mask |= vbit;
                            }
                        }
                    }
                    uint lp_tok = pos;
                    pos++;
                    uint hdr_pt  = bck_chain_pt(facts, ctx, lp_tok);
                    uint exit_pt = bck_alloc_pt(facts, lp_tok);
                    if (var_id < BCK_MAX_VARS && hdr_pt != BCK_NO_PT) {
                        facts.pt_def[hdr_pt]    |= (1UL << var_id);
                        facts.pt_reinit[hdr_pt] |= (1UL << var_id);
                    }
                    if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                        pos++;
                        ctx.scope_depth++;
                        bck_push_ctrl(ctx, BCK_CTRL_LOOP, hdr_pt, exit_pt, var_id, 0u, 0u);
                    } else {
                        ctx.cur_pt = exit_pt;
                    }
                    continue;
                }
                if (pos < limit && tokens[pos].kind == TOK_KW_IF) {
                    // `let r = if c { &x } else { &y };`
                    if (!is_wildcard && var_hash != 0u) {
                        var_id = bck_declare_var(facts, ctx, var_hash);
                        if (var_id < BCK_MAX_VARS) {
                            ulong vbit = 1UL << var_id;
                            if ((ty_flags & BCK_TY_IS_REF) != 0u) {
                                facts.var_is_ref_mask |= vbit;
                                if ((ty_flags & BCK_TY_IS_MUT_REF) != 0u) facts.var_is_mut_ref_mask |= vbit;
                            } else if ((ty_flags & BCK_TY_IS_MOVE) != 0u) {
                                facts.var_is_move_mask |= vbit;
                            }
                        }
                    }
                    uint if_tok = pos;
                    pos++;
                    uint cond_start = pos;
                    uint cond_end = bck_find_cond_end(tokens, cond_start, limit, noncopy_hashes, noncopy_mask);
                    uint cond_pt = bck_chain_pt(facts, ctx, if_tok);
                    uint join_pt = bck_alloc_pt(facts, cond_end);
                    bck_scan_expr(tokens, cond_start, cond_end,
                        noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                        method_hashes, method_kinds, method_mask,
                        fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                        facts, ctx, cond_pt, BCK_NO_VAR, false, false);
                    pos = cond_end;
                    if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                        pos++;
                        ctx.scope_depth++;
                        bck_push_ctrl(ctx, BCK_CTRL_IF_THEN, cond_pt, join_pt, var_id, 1u, 0u);
                    } else {
                        bck_add_edge(facts, cond_pt, join_pt);
                        ctx.cur_pt = join_pt;
                    }
                    continue;
                }
                if (pos < limit && tokens[pos].kind == TOK_KW_MATCH) {
                    // `let x = match e { ... };`
                    if (!is_wildcard && var_hash != 0u) {
                        var_id = bck_declare_var(facts, ctx, var_hash);
                        if (var_id < BCK_MAX_VARS) {
                            ulong vbit = 1UL << var_id;
                            if ((ty_flags & BCK_TY_IS_REF) != 0u) {
                                facts.var_is_ref_mask |= vbit;
                                if ((ty_flags & BCK_TY_IS_MUT_REF) != 0u) facts.var_is_mut_ref_mask |= vbit;
                            } else if ((ty_flags & BCK_TY_IS_MOVE) != 0u) {
                                facts.var_is_move_mask |= vbit;
                            }
                        }
                    }
                    uint mt_tok = pos;
                    pos++;
                    uint sc_start = pos;
                    uint sc_end = bck_find_cond_end(tokens, sc_start, limit, noncopy_hashes, noncopy_mask);
                    uint scrut_pt = bck_chain_pt(facts, ctx, mt_tok);
                    uint join_pt  = bck_alloc_pt(facts, sc_end);
                    bck_scan_expr(tokens, sc_start, sc_end,
                        noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                        method_hashes, method_kinds, method_mask,
                        fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                        facts, ctx, scrut_pt, BCK_NO_VAR, false, false);
                    pos = sc_end;
                    if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                        pos++;
                        ctx.scope_depth++;
                        bck_push_ctrl(ctx, BCK_CTRL_MATCH, scrut_pt, join_pt, var_id, 1u, 0u);
                    } else {
                        bck_add_edge(facts, scrut_pt, join_pt);
                        ctx.cur_pt = join_pt;
                    }
                    continue;
                }

                // Regular `let x = expr;`
                // Scan RHS BEFORE declaring `x` in active scope so `let x = x + 1;` reads outer `x`!
                uint rhs_start = pos;
                uint rhs_end = bck_find_stmt_end(tokens, rhs_start, limit);
                uint lpt = bck_chain_pt(facts, ctx, let_tok);

                // Reserve slot `new_v` without activating yet so RHS can still bind loans/subsets to `new_v`
                // while `bck_lookup_var` still resolves shadowed names to the outer variable!
                uint new_v = BCK_NO_VAR;
                if (!is_wildcard && var_hash != 0u) {
                    if (facts.num_vars < BCK_MAX_VARS) {
                        new_v = facts.num_vars;
                        facts.num_vars = new_v + 1u;
                        ctx.var_hashes[new_v] = var_hash;
                        ctx.var_scopes[new_v] = ctx.scope_depth;
                    } else {
                        new_v = bck_lookup_var(ctx, BCK_MAX_VARS, var_hash);
                    }
                    if (new_v < BCK_MAX_VARS) {
                        ulong vbit = 1UL << new_v;
                        if ((ty_flags & BCK_TY_IS_REF) != 0u) {
                            facts.var_is_ref_mask |= vbit;
                            if ((ty_flags & BCK_TY_IS_MUT_REF) != 0u) facts.var_is_mut_ref_mask |= vbit;
                        } else if ((ty_flags & BCK_TY_IS_MOVE) != 0u) {
                            facts.var_is_move_mask |= vbit;
                        }
                    }
                }

                bck_scan_expr(tokens, rhs_start, rhs_end,
                    noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                    method_hashes, method_kinds, method_mask,
                    fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                    facts, ctx, lpt, new_v, true, false);

                if (new_v < BCK_MAX_VARS) {
                    ctx.var_active_mask |= (1UL << new_v);
                    if (lpt != BCK_NO_PT) {
                        facts.pt_def[lpt]    |= (1UL << new_v);
                        facts.pt_reinit[lpt] |= (1UL << new_v);
                    }
                }

                pos = rhs_end;
                if (pos < limit && tokens[pos].kind == TOK_SEMI) pos++;
                continue;
            } else {
                // Uninitialized `let x: T;`
                uint end_s = bck_find_stmt_end(tokens, pos, limit);
                if (!is_wildcard && var_hash != 0u) {
                    var_id = bck_declare_var(facts, ctx, var_hash);
                    if (var_id < BCK_MAX_VARS) {
                        ulong vbit = 1UL << var_id;
                        if ((ty_flags & BCK_TY_IS_REF) != 0u) {
                            facts.var_is_ref_mask |= vbit;
                            if ((ty_flags & BCK_TY_IS_MUT_REF) != 0u) facts.var_is_mut_ref_mask |= vbit;
                        } else if ((ty_flags & BCK_TY_IS_MOVE) != 0u) {
                            facts.var_is_move_mask |= vbit;
                        }
                    }
                }
                pos = end_s;
                if (pos < limit && tokens[pos].kind == TOK_SEMI) pos++;
                continue;
            }
        }

        // --- Assignment or Expression / Tail Statement ---
        uint stmt_start = pos;
        uint stmt_end = bck_find_stmt_end(tokens, stmt_start, limit);
        bool has_semi = (stmt_end < limit && tokens[stmt_end].kind == TOK_SEMI);
        bool is_block_tail = (!has_semi && stmt_end < limit && tokens[stmt_end].kind == TOK_RBRACE);

        // Search for top-level assignment operator (`=`, `+=`, ...) in `[stmt_start, stmt_end)`
        uint eq_pos = BCK_INVALID_U32;
        {
            uint pd = 0u;
            uint bd = 0u;
            uint cd = 0u;
            for (uint q = stmt_start; q < stmt_end; q++) {
                uint qk = tokens[q].kind;
                if (qk == TOK_LPAREN) pd++;
                else if (qk == TOK_RPAREN && pd > 0u) pd = pd - 1u;
                else if (qk == TOK_LBRACKET) bd++;
                else if (qk == TOK_RBRACKET && bd > 0u) bd = bd - 1u;
                else if (qk == TOK_LBRACE) cd++;
                else if (qk == TOK_RBRACE && cd > 0u) cd = cd - 1u;
                else if (pd == 0u && bd == 0u && cd == 0u && bck_is_assign_op(qk)) {
                    eq_pos = q;
                    break;
                }
            }
        }

        if (eq_pos != BCK_INVALID_U32) {
            uint op = tokens[eq_pos].kind;
            uint rhs_start = eq_pos + 1u;
            uint rhs_end = stmt_end;

            if (tokens[stmt_start].kind == TOK_STAR) {
                // Deref assignment: `*r = rhs;` or `*r += rhs;`
                uint apt = bck_chain_pt(facts, ctx, stmt_start);
                bck_scan_expr(tokens, rhs_start, rhs_end,
                    noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                    method_hashes, method_kinds, method_mask,
                    fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                    facts, ctx, apt, BCK_NO_VAR, false, false);
                uint rp = stmt_start + 1u;
                if (rp < eq_pos && tokens[rp].kind == TOK_LPAREN) rp++;
                if (rp < eq_pos && (tokens[rp].kind == TOK_IDENT || bck_is_self_val(tokens[rp]))) {
                    uint rh = bck_is_self_val(tokens[rp]) ? BCK_HASH_SELF : tokens[rp].data;
                    uint rv = bck_lookup_var(ctx, facts.num_vars, rh);
                    if (rv < BCK_MAX_VARS && apt != BCK_NO_PT) {
                        ulong rbit = 1UL << rv;
                        facts.pt_use[apt] |= rbit;
                        if (((facts.var_is_ref_mask & rbit) != 0UL) && ((facts.var_is_mut_ref_mask & rbit) == 0UL)) {
                            facts.pt_ret_info[apt] |= BCK_RET_IMMEDIATE_CONFLICT;
                        }
                    }
                }
            } else if (eq_pos == stmt_start + 1u
                       && (tokens[stmt_start].kind == TOK_IDENT || bck_is_self_val(tokens[stmt_start]))) {
                // Direct variable assignment: `x = rhs;` or `x += rhs;`
                uint lh = bck_is_self_val(tokens[stmt_start]) ? BCK_HASH_SELF : tokens[stmt_start].data;
                uint lv = bck_lookup_var(ctx, facts.num_vars, lh);
                bool rhs_is_ref_rebind = (op == TOK_EQ && rhs_start < rhs_end)
                    && (tokens[rhs_start].kind == TOK_AMP
                        || tokens[rhs_start].kind == TOK_AMP_AMP
                        || (lv < BCK_MAX_VARS && ((facts.var_is_ref_mask & (1UL << lv)) != 0UL)));

                if (op == TOK_EQ && rhs_start < rhs_end && tokens[rhs_start].kind == TOK_KW_IF) {
                    // `x = if c { ... } else { ... };`
                    pos = rhs_start + 1u;
                    uint cond_start = pos;
                    uint cond_end = bck_find_cond_end(tokens, cond_start, limit, noncopy_hashes, noncopy_mask);
                    uint cond_pt = bck_chain_pt(facts, ctx, rhs_start);
                    uint join_pt = bck_alloc_pt(facts, cond_end);
                    bck_scan_expr(tokens, cond_start, cond_end,
                        noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                        method_hashes, method_kinds, method_mask,
                        fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                        facts, ctx, cond_pt, BCK_NO_VAR, false, false);
                    pos = cond_end;
                    if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                        pos++;
                        ctx.scope_depth++;
                        bck_push_ctrl(ctx, BCK_CTRL_IF_THEN, cond_pt, join_pt, lv, 2u, 0u);
                    } else {
                        bck_add_edge(facts, cond_pt, join_pt);
                        ctx.cur_pt = join_pt;
                    }
                    continue;
                }
                if (op == TOK_EQ && rhs_start < rhs_end && tokens[rhs_start].kind == TOK_KW_MATCH) {
                    pos = rhs_start + 1u;
                    uint sc_start = pos;
                    uint sc_end = bck_find_cond_end(tokens, sc_start, limit, noncopy_hashes, noncopy_mask);
                    uint scrut_pt = bck_chain_pt(facts, ctx, rhs_start);
                    uint join_pt = bck_alloc_pt(facts, sc_end);
                    bck_scan_expr(tokens, sc_start, sc_end,
                        noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                        method_hashes, method_kinds, method_mask,
                        fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                        facts, ctx, scrut_pt, BCK_NO_VAR, false, false);
                    if (lv < BCK_MAX_VARS && scrut_pt != BCK_NO_PT) {
                        ulong lbit = 1UL << lv;
                        facts.pt_mutated[scrut_pt] |= lbit;
                        facts.pt_def[scrut_pt]     |= lbit;
                        facts.pt_reinit[scrut_pt]  |= lbit;
                    }
                    pos = sc_end;
                    if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                        pos++;
                        ctx.scope_depth++;
                        bck_push_ctrl(ctx, BCK_CTRL_MATCH, scrut_pt, join_pt, lv, 2u, 0u);
                    } else {
                        bck_add_edge(facts, scrut_pt, join_pt);
                        ctx.cur_pt = join_pt;
                    }
                    continue;
                }
                bool assign_lbl_loop = (op == TOK_EQ && rhs_start + 3u < rhs_end
                    && tokens[rhs_start].kind == TOK_APOSTROPHE
                    && tokens[rhs_start + 1u].kind == TOK_IDENT
                    && tokens[rhs_start + 2u].kind == TOK_COLON
                    && tokens[rhs_start + 3u].kind == TOK_KW_LOOP);
                if (op == TOK_EQ && rhs_start < rhs_end &&
                    (tokens[rhs_start].kind == TOK_KW_LOOP || assign_lbl_loop)) {
                    uint lp_pos = assign_lbl_loop ? (rhs_start + 3u) : rhs_start;
                    pos = lp_pos + 1u;
                    uint hdr_pt = bck_chain_pt(facts, ctx, lp_pos);
                    uint exit_pt = bck_alloc_pt(facts, lp_pos);
                    if (lv < BCK_MAX_VARS && hdr_pt != BCK_NO_PT) {
                        ulong lbit = 1UL << lv;
                        facts.pt_mutated[hdr_pt] |= lbit;
                        facts.pt_def[hdr_pt]     |= lbit;
                        facts.pt_reinit[hdr_pt]  |= lbit;
                    }
                    if (pos < limit && tokens[pos].kind == TOK_LBRACE) {
                        pos++;
                        ctx.scope_depth++;
                        bck_push_ctrl(ctx, BCK_CTRL_LOOP, hdr_pt, exit_pt, lv, 0u, 0u);
                    } else {
                        ctx.cur_pt = exit_pt;
                    }
                    continue;
                }
                if (op == TOK_EQ && rhs_start < rhs_end && tokens[rhs_start].kind == TOK_LBRACE) {
                    uint bpt = bck_chain_pt(facts, ctx, rhs_start);
                    if (lv < BCK_MAX_VARS && bpt != BCK_NO_PT) {
                        ulong lbit = 1UL << lv;
                        facts.pt_mutated[bpt] |= lbit;
                        facts.pt_def[bpt]     |= lbit;
                        facts.pt_reinit[bpt]  |= lbit;
                    }
                    pos = rhs_start + 1u;
                    ctx.scope_depth++;
                    bck_push_ctrl(ctx, BCK_CTRL_BLOCK, bpt, BCK_NO_PT, lv, 0u, 0u);
                    continue;
                }

                if (op == TOK_EQ && rhs_is_ref_rebind) {
                    // Re-binding reference `r = &y;` or `r = p;`:
                    // Single point with `pt_def[p] |= {r}` kills old origin and issues new loan!
                    uint apt = bck_chain_pt(facts, ctx, stmt_start);
                    bck_scan_expr(tokens, rhs_start, rhs_end,
                        noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                        method_hashes, method_kinds, method_mask,
                        fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                        facts, ctx, apt, lv, false, false);
                    if (lv < BCK_MAX_VARS && apt != BCK_NO_PT) {
                        ulong lbit = 1UL << lv;
                        facts.pt_mutated[apt] |= lbit;
                        facts.pt_def[apt]     |= lbit;
                        facts.pt_reinit[apt]  |= lbit;
                    }
                } else if (op == TOK_EQ) {
                    // Value overwrite `x = rhs;`: evaluate RHS before LHS write so NLL drops borrows used only in RHS
                    if (bck_range_has_ident(tokens, rhs_start, rhs_end)) {
                        uint rhs_pt = bck_chain_pt(facts, ctx, rhs_start);
                        bck_scan_expr(tokens, rhs_start, rhs_end,
                            noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                            method_hashes, method_kinds, method_mask,
                            fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                            facts, ctx, rhs_pt, BCK_NO_VAR, false, false);
                    }
                    uint lhs_pt = bck_chain_pt(facts, ctx, stmt_start);
                    if (lv < BCK_MAX_VARS && lhs_pt != BCK_NO_PT) {
                        ulong lbit = 1UL << lv;
                        facts.pt_mutated[lhs_pt] |= lbit;
                        facts.pt_def[lhs_pt]     |= lbit;
                        facts.pt_reinit[lhs_pt]  |= lbit;
                    }
                } else {
                    // Compound assignment `x += rhs;`: reads AND mutates `x`, does NOT reinit
                    if (bck_range_has_ident(tokens, rhs_start, rhs_end)) {
                        uint rhs_pt = bck_chain_pt(facts, ctx, rhs_start);
                        bck_scan_expr(tokens, rhs_start, rhs_end,
                            noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                            method_hashes, method_kinds, method_mask,
                            fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                            facts, ctx, rhs_pt, BCK_NO_VAR, false, false);
                    }
                    uint lhs_pt = bck_chain_pt(facts, ctx, stmt_start);
                    if (lv < BCK_MAX_VARS && lhs_pt != BCK_NO_PT) {
                        ulong lbit = 1UL << lv;
                        facts.pt_use[lhs_pt]     |= lbit;
                        facts.pt_mutated[lhs_pt] |= lbit;
                    }
                }
            } else {
                // Place assignment `p.x = rhs;` or `a[i] = rhs;` or `r.x = rhs;`
                if (bck_range_has_ident(tokens, rhs_start, rhs_end)) {
                    uint rhs_pt = bck_chain_pt(facts, ctx, rhs_start);
                    bck_scan_expr(tokens, rhs_start, rhs_end,
                        noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                        method_hashes, method_kinds, method_mask,
                        fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                        facts, ctx, rhs_pt, BCK_NO_VAR, false, false);
                }
                uint lhs_pt = bck_chain_pt(facts, ctx, stmt_start);
                if (tokens[stmt_start].kind == TOK_IDENT || bck_is_self_val(tokens[stmt_start])) {
                    uint lh = bck_is_self_val(tokens[stmt_start]) ? BCK_HASH_SELF : tokens[stmt_start].data;
                    uint lv = bck_lookup_var(ctx, facts.num_vars, lh);
                    if (lv < BCK_MAX_VARS && lhs_pt != BCK_NO_PT) {
                        ulong lbit = 1UL << lv;
                        facts.pt_use[lhs_pt] |= lbit;
                        if ((facts.var_is_ref_mask & lbit) != 0UL) {
                            if ((facts.var_is_mut_ref_mask & lbit) == 0UL) {
                                facts.pt_ret_info[lhs_pt] |= BCK_RET_IMMEDIATE_CONFLICT;
                            }
                        } else {
                            facts.pt_mutated[lhs_pt] |= lbit;
                        }
                    }
                }
                // Scan index expressions `[idx]` on the LHS
                uint lp = stmt_start + 1u;
                for (uint lstep = 0u; lstep < (eq_pos - stmt_start); lstep++) {
                    if (lp >= eq_pos) break;
                    if (tokens[lp].kind == TOK_LBRACKET) {
                        uint idx_end = bck_skip_balanced(tokens, lp, eq_pos, TOK_LBRACKET, TOK_RBRACKET);
                        if (idx_end > lp + 1u) {
                            bck_scan_expr(tokens, lp + 1u, idx_end - 1u,
                                noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                                method_hashes, method_kinds, method_mask,
                                fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                                facts, ctx, lhs_pt, BCK_NO_VAR, false, false);
                        }
                        lp = idx_end;
                        continue;
                    }
                    lp++;
                }
            }
        } else if (stmt_start < stmt_end) {
            // Expression statement or block tail expression
            uint ept = bck_chain_pt(facts, ctx, stmt_start);
            bool do_ret = is_block_tail && (top.is_tail_ctx != 0u);
            uint tgt = is_block_tail ? top.assign_target : BCK_NO_VAR;
            bool is_let_t = is_block_tail && ((top.assign_flags & 1u) != 0u);
            bck_scan_expr(tokens, stmt_start, stmt_end,
                noncopy_hashes, noncopy_mask, copy_hashes, copy_mask,
                method_hashes, method_kinds, method_mask,
                fn_ret_hashes, fn_ret_kinds, fn_ret_mask,
                facts, ctx, ept, tgt, is_let_t, do_ret);
            if (is_block_tail && tgt < BCK_MAX_VARS && ept != BCK_NO_PT) {
                ulong tbit = 1UL << tgt;
                facts.pt_def[ept]    |= tbit;
                facts.pt_reinit[ept] |= tbit;
                if ((top.assign_flags & 2u) != 0u) {
                    facts.pt_mutated[ept] |= tbit;
                }
            }
            if (is_block_tail && ((top.assign_flags & 4u) != 0u)) {
                ctx.cur_pt = BCK_NO_PT;
            }
        }

        pos = stmt_end;
        if (pos < limit && tokens[pos].kind == TOK_SEMI) pos++;
        if (pos <= guard && (pos >= limit || tokens[pos].kind != TOK_RBRACE)) {
            pos = guard + 1u;
        }
    }
}

kernel void bck_extract_facts(
    device const Token*     tokens         BCK_BUF(0),
    device const BckFnSpan* fn_spans       BCK_BUF(1),
    device const uint*      noncopy_hashes BCK_BUF(2),
    device const uint*      copy_hashes    BCK_BUF(3),
    device const uint*      method_hashes  BCK_BUF(4),
    device const uint*      method_kinds   BCK_BUF(5),
    device const uint*      fn_ret_hashes  BCK_BUF(6),
    device const uint*      fn_ret_kinds   BCK_BUF(7),
    device BckFnFacts*      all_facts      BCK_BUF(8),
    constant BckParams&     params         BCK_BUF(9),
    uint gid BCK_GID
) {
    if (gid >= params.num_fns) return;
    bck_extract_single_fn(
        tokens,
        fn_spans[gid],
        noncopy_hashes, params.noncopy_mask,
        copy_hashes,    params.copy_mask,
        method_hashes,  method_kinds, params.method_mask,
        fn_ret_hashes,  fn_ret_kinds, params.ref_fn_mask,
        all_facts[gid]
    );
}

// ============================================================================
// Pass B2: Parallel GPU Polonius-Style Datalog Fixed-Point Solver
// ============================================================================

kernel void bck_solve_polonius(
    device const BckFnFacts* all_facts BCK_BUF(0),
    device BckFnResult*      results   BCK_BUF(1),
    constant uint&           num_fns   BCK_BUF(2),
    uint gid BCK_GID
) {
    if (gid >= num_fns) return;

    device const BckFnFacts& facts = all_facts[gid];

    BckFnResult res;
    res.error_code     = ERR_NONE;
    res.error_tok      = 0u;
    res.num_points     = facts.num_points;
    res.num_vars       = facts.num_vars;
    res.num_loans      = facts.num_loans;
    res.num_edges      = facts.num_edges;
    res.liveness_iters = 0u;
    res.solver_iters   = 0u;

    if ((facts.fn_flags & BCK_FN_SKIPPED) != 0u || facts.num_points == 0u) {
        results[gid] = res;
        return;
    }
    if (facts.early_err_code != ERR_NONE) {
        res.error_code = facts.early_err_code;
        res.error_tok  = facts.early_err_tok;
        results[gid]   = res;
        return;
    }

    uint P = (facts.num_points <= BCK_MAX_POINTS) ? facts.num_points : BCK_MAX_POINTS;
    uint V = (facts.num_vars   <= BCK_MAX_VARS)   ? facts.num_vars   : BCK_MAX_VARS;
    uint L = (facts.num_loans  <= BCK_MAX_LOANS)  ? facts.num_loans  : BCK_MAX_LOANS;
    uint E = (facts.num_edges  <= BCK_MAX_EDGES)  ? facts.num_edges  : BCK_MAX_EDGES;
    uint S = (facts.num_subsets <= BCK_MAX_SUBSETS) ? facts.num_subsets : BCK_MAX_SUBSETS;

    // 1. Precompute per-variable loan masks (`var_all_loans[v]`, `var_mut_loans[v]`)
    uint var_all_loans[BCK_MAX_VARS];
    uint var_mut_loans[BCK_MAX_VARS];
    uint origin_loans[BCK_MAX_VARS];
    for (uint v = 0u; v < V; v++) {
        var_all_loans[v] = 0u;
        var_mut_loans[v] = 0u;
        origin_loans[v]  = facts.var_init_loans[v];
    }
    uint loan_mut_mask = facts.loan_mut_mask;
    for (uint l = 0u; l < L; l++) {
        uint lv = facts.loan_var[l];
        if (lv < V) {
            uint lbit = (1u << l);
            var_all_loans[lv] |= lbit;
            if ((loan_mut_mask & lbit) != 0u) {
                var_mut_loans[lv] |= lbit;
            }
        }
    }

    // 2. Polonius Origin Subset Closure Fixed Point: `origin_loans[to] |= origin_loans[from]`
    if (S > 0u && L > 0u) {
        for (uint iter = 0u; iter < BCK_MAX_SUBSETS + 1u; iter++) {
            bool changed = false;
            for (uint s = 0u; s < S; s++) {
                uint packed = facts.subsets[s];
                uint from_v = (packed >> 8) & 0xFFu;
                uint to_v   = packed & 0xFFu;
                if (from_v < V && to_v < V) {
                    uint next_o = origin_loans[to_v] | origin_loans[from_v];
                    if (next_o != origin_loans[to_v]) {
                        origin_loans[to_v] = next_o;
                        changed = true;
                    }
                }
            }
            if (!changed) break;
        }
    }

    ulong vars_with_origins = 0UL;
    for (uint v = 0u; v < V; v++) {
        if (origin_loans[v] != 0u) {
            vars_with_origins |= (1UL << v);
        }
    }

    // Shared 64-bit per-point bitmask buffers:
    // First used for Backward Liveness (`live_in`/`live_out`), then reused for Move State (`moved_in`/`moved_out`).
    ulong state_in[BCK_MAX_POINTS];
    ulong state_out[BCK_MAX_POINTS];
    uint  active_origin_loans[BCK_MAX_POINTS];
    uint  loan_live_in[BCK_MAX_POINTS];
    uint  loan_live_out[BCK_MAX_POINTS];

    // 3. Backward Liveness Fixed Point (exact Polonius NLL):
    //    `live_out[from] |= live_in[to]`
    //    `live_in[p] = pt_use[p] | (live_out[p] & ~pt_def[p])`
    uint live_iters = 0u;
    if (vars_with_origins != 0UL) {
        for (uint p = 0u; p < P; p++) {
            state_in[p]  = facts.pt_use[p];
            state_out[p] = 0UL;
        }
        for (uint iter = 0u; iter < BCK_MAX_POINTS + 2u; iter++) {
            live_iters++;
            bool changed = false;
            for (uint e = 0u; e < E; e++) {
                uint packed = facts.edges[e];
                uint from_p = (packed >> 8) & 0xFFu;
                uint to_p   = packed & 0xFFu;
                if (from_p < P && to_p < P) {
                    ulong next_out = state_out[from_p] | state_in[to_p];
                    if (next_out != state_out[from_p]) {
                        state_out[from_p] = next_out;
                        ulong next_in = facts.pt_use[from_p] | (next_out & ~facts.pt_def[from_p]);
                        if (next_in != state_in[from_p]) {
                            state_in[from_p] = next_in;
                        }
                        changed = true;
                    }
                }
            }
            if (!changed) break;
        }

        // Project live ref variables at each point into `active_origin_loans[p]`
        for (uint p = 0u; p < P; p++) {
            ulong live_refs = state_in[p] & vars_with_origins;
            uint act = 0u;
            if (live_refs != 0UL) {
                for (uint v = 0u; v < V; v++) {
                    if ((live_refs & (1UL << v)) != 0UL) {
                        act |= origin_loans[v];
                    }
                }
            }
            active_origin_loans[p] = act;
        }
    } else {
        for (uint p = 0u; p < P; p++) {
            active_origin_loans[p] = 0u;
        }
    }
    res.liveness_iters = live_iters;

    // 4. Forward Polonius Loan Propagation Fixed Point (`loan_live_at(L, P)`):
    //    `loan_live_in[to] |= loan_live_out[from] & active_origin_loans[to]`
    //    `loan_live_out[p]  = loan_live_in[p] | pt_loan_issued[p]`
    uint solve_iters = 0u;
    for (uint p = 0u; p < P; p++) {
        loan_live_in[p]  = 0u;
        loan_live_out[p] = facts.pt_loan_issued[p];
    }
    if (L > 0u && vars_with_origins != 0UL) {
        for (uint iter = 0u; iter < BCK_MAX_POINTS + 2u; iter++) {
            solve_iters++;
            bool changed = false;
            for (uint e = 0u; e < E; e++) {
                uint packed = facts.edges[e];
                uint from_p = (packed >> 8) & 0xFFu;
                uint to_p   = packed & 0xFFu;
                if (from_p < P && to_p < P) {
                    uint flowed = loan_live_out[from_p] & active_origin_loans[to_p];
                    uint next_in = loan_live_in[to_p] | flowed;
                    if (next_in != loan_live_in[to_p]) {
                        loan_live_in[to_p] = next_in;
                        loan_live_out[to_p] = next_in | facts.pt_loan_issued[to_p];
                        changed = true;
                    }
                }
            }
            if (!changed) break;
        }
    }

    // 5. Forward Move-State Fixed Point (`moved_in[p]`, `moved_out[p]`):
    //    `moved_in[to]  |= moved_out[from]`
    //    `moved_out[p]   = ((moved_in[p] & ~pt_reinit[p]) | pt_moved[p]) & var_is_move_mask`
    ulong move_mask = facts.var_is_move_mask;
    for (uint p = 0u; p < P; p++) {
        state_in[p]  = 0UL;
        state_out[p] = facts.pt_moved[p] & move_mask;
    }
    if (move_mask != 0UL) {
        for (uint iter = 0u; iter < BCK_MAX_POINTS + 2u; iter++) {
            solve_iters++;
            bool changed = false;
            for (uint e = 0u; e < E; e++) {
                uint packed = facts.edges[e];
                uint from_p = (packed >> 8) & 0xFFu;
                uint to_p   = packed & 0xFFu;
                if (from_p < P && to_p < P) {
                    ulong next_in = state_in[to_p] | state_out[from_p];
                    if (next_in != state_in[to_p]) {
                        state_in[to_p] = next_in;
                        state_out[to_p] = ((next_in & ~facts.pt_reinit[to_p]) | facts.pt_moved[to_p]) & move_mask;
                        changed = true;
                    }
                }
            }
            if (!changed) break;
        }
    }
    res.solver_iters = solve_iters;

    // 6. Polonius Error Rule Evaluation (deterministic program-point order 0..P)
    for (uint p = 0u; p < P; p++) {
        uint rinfo = facts.pt_ret_info[p];
        uint ptok  = facts.pt_tok[p];

        // 6a. Immediate intra-statement violations
        if ((rinfo & BCK_RET_IMMEDIATE_UAM) != 0u) {
            res.error_code = ERR_USE_AFTER_MOVE;
            res.error_tok  = ptok;
            break;
        }
        if ((rinfo & BCK_RET_IMMEDIATE_CONFLICT) != 0u) {
            res.error_code = ERR_BORROW_CONFLICT;
            res.error_tok  = ptok;
            break;
        }
        if ((rinfo & (BCK_RET_DIRECT_LOCAL_REF | BCK_RET_IMMEDIATE_DANGLING)) != 0u) {
            res.error_code = ERR_DANGLING_REF;
            res.error_tok  = ptok;
            break;
        }

        // 6b. Use-After-Move (`ERR_USE_AFTER_MOVE`):
        //     Reading, borrowing, or moving a non-Copy variable while it is in `moved_in[p]`.
        ulong moved_in_p = state_in[p];
        if (moved_in_p != 0UL) {
            ulong used_or_borr = facts.pt_use[p] | facts.pt_moved[p]
                | facts.pt_borrow_imm[p] | facts.pt_borrow_mut[p];
            if ((used_or_borr & moved_in_p) != 0UL) {
                res.error_code = ERR_USE_AFTER_MOVE;
                res.error_tok  = ptok;
                break;
            }
        }

        // 6c. Borrow Conflict (`ERR_BORROW_CONFLICT`):
        //     - Mutating, `&mut`-borrowing, or moving `v` while ANY loan of `v` is live at `p`.
        //     - `&`-borrowing or directly reading `v` while a MUTABLE loan of `v` is live at `p`.
        uint active_loans = loan_live_in[p];
        if (active_loans != 0u) {
            ulong mut_access = facts.pt_mutated[p] | facts.pt_borrow_mut[p] | facts.pt_moved[p];
            ulong imm_access = facts.pt_borrow_imm[p] | facts.pt_use[p];
            ulong touched    = mut_access | imm_access;
            bool found_conflict = false;
            if (touched != 0UL) {
                for (uint v = 0u; v < V; v++) {
                    ulong vbit = 1UL << v;
                    if ((touched & vbit) == 0UL) continue;
                    uint loans_v = active_loans & var_all_loans[v];
                    if (loans_v == 0u) continue;
                    if ((mut_access & vbit) != 0UL) {
                        found_conflict = true;
                        break;
                    }
                    uint mut_loans_v = active_loans & var_mut_loans[v];
                    if (mut_loans_v != 0u && ((imm_access & vbit) != 0UL)) {
                        found_conflict = true;
                        break;
                    }
                }
            }
            if (found_conflict) {
                res.error_code = ERR_BORROW_CONFLICT;
                res.error_tok  = ptok;
                break;
            }
        }

        // 6d. Dangling Reference (`ERR_DANGLING_REF`):
        //     Returning a reference whose inferred origin contains a live loan of a local variable.
        uint rv = rinfo & BCK_RET_VAR_MASK;
        if (rv < V) {
            uint live_here = loan_live_in[p] | facts.pt_loan_issued[p];
            uint escaping = origin_loans[rv] & live_here & facts.loan_local_mask;
            if (escaping != 0u) {
                res.error_code = ERR_DANGLING_REF;
                res.error_tok  = ptok;
                break;
            }
        }
    }

    results[gid] = res;
}
