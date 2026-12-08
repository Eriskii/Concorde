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
constant uint BCK_FN_SELF_COPY   = (1u << 3);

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
constant uint BCK_HASH_CHUNKS_EXACT      = 0x58ae5b97u;
constant uint BCK_HASH_CHUNKS_EXACT_MUT  = 0x862ca3eeu;
constant uint BCK_HASH_ROTATE_LEFT       = 0x2839d9c6u;
constant uint BCK_HASH_ROTATE_RIGHT      = 0xd4e90c7bu;
constant uint BCK_HASH_SWAP_REMOVE       = 0xa410a1afu;
constant uint BCK_HASH_DEDUP             = 0xe91cf76fu;
constant uint BCK_HASH_POP_FIRST         = 0xec1fe6d9u;
constant uint BCK_HASH_POP_LAST          = 0xe97a8ee1u;
constant uint BCK_HASH_RETAIN            = 0x88bcc57cu;
constant uint BCK_HASH_INSERT_STR        = 0x38900360u;
constant uint BCK_HASH_SPLIT_OFF         = 0x5794ed79u;
constant uint BCK_HASH_APPEND            = 0x069982e1u;
constant uint BCK_HASH_PUSH_STR          = 0x5ed1d569u;
constant uint BCK_HASH_TRUNCATE          = 0x423c87b7u;
constant uint BCK_HASH_RESERVE           = 0x27291b4bu;
constant uint BCK_HASH_RESIZE            = 0xd17cb9a1u;
constant uint BCK_HASH_ENTRY             = 0xcac3d793u;
constant uint BCK_HASH_ENTRY_GET_MUT     = 0x9075c5b1u;
constant uint BCK_HASH_ENTRY_INSERT_MUT  = 0x2a46da0cu;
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
constant uint BCK_HASH_ERIS_WRITE_I64  = 0xe5db0862u;
constant uint BCK_HASH_ERIS_FMT_PUSH   = 0xbbaa532du;
constant uint BCK_HASH_ERIS_VEC_STRIDE = 0x8bd47df3u;
constant uint BCK_HASH_ERIS_VEC_LOAD   = 0xdc2c715eu;
constant uint BCK_HASH_ERIS_VEC_STORE  = 0xe9cb40afu;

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
        || h == BCK_HASH_CHUNKS_EXACT_MUT || h == BCK_HASH_ROTATE_LEFT || h == BCK_HASH_ROTATE_RIGHT
        || h == BCK_HASH_SWAP_REMOVE || h == BCK_HASH_DEDUP
        || h == BCK_HASH_PUSH_BACK || h == BCK_HASH_PUSH_FRONT
        || h == BCK_HASH_POP_FRONT || h == BCK_HASH_POP_BACK
        || h == BCK_HASH_FRONT_MUT || h == BCK_HASH_BACK_MUT
        || h == BCK_HASH_POP_FIRST || h == BCK_HASH_POP_LAST || h == BCK_HASH_RETAIN
        || h == BCK_HASH_INSERT_STR || h == BCK_HASH_SPLIT_OFF || h == BCK_HASH_APPEND
        || h == BCK_HASH_PUSH_STR || h == BCK_HASH_TRUNCATE
        || h == BCK_HASH_RESERVE || h == BCK_HASH_RESIZE
        || h == BCK_HASH_ENTRY || h == BCK_HASH_ENTRY_GET_MUT || h == BCK_HASH_ENTRY_INSERT_MUT;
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

