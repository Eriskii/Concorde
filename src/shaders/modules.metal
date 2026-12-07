// GPU-parallel Token-Level Module Path Hashing & Remapping Kernels (Track 3A).
//
// Operates directly on flat GPU `Token[]` + `tok_hi32[]` buffers, collapsing qualified
// module paths (`a::b::c`, `crate::foo::bar`, `self::helper`, `super::item`) and remapping
// scoped `use` aliases into deterministic mangled FNV-1a hashes in parallel:
//   - Pass R1 (`mod_remap_tokens`):
//       1 GPU thread per token checks maximal module-path candidates (1..=4 segments),
//       probes a scoped open-addressing hash table for the longest / narrowest-scope
//       matching `ModRemapRule`, and marks mathematically disjoint rename/drop actions.
//   - Pass R2 (`mod_remap_keep_flags`):
//       Converts per-token actions into 0/1 keep flags for `encode_scan_u32`.
//   - Pass R3 (`mod_remap_compact`):
//       Stream-compacts rewritten concrete tokens into a dense output buffer (zero atomics).
//
// Apple M5 AGX Safety Rules strictly enforced throughout:
//   - Zero nullptr device pointers.
//   - Zero backwards-decrementing loops (all loops strictly forward-striding and bounded).
//   - Zero recursion.
//   - Zero `switch` statements and zero `uchar` indexing/switches.

constant uint MOD_ACT_KEEP   = 0u;
constant uint MOD_ACT_DROP   = 1u;
constant uint MOD_ACT_RENAME = 2u;

constant uint MOD_MAX_SEGS   = 4u;
constant uint MOD_PATH_SEED  = 0x7E57C0DEu;
constant uint MOD_HASH_SELF  = 0x645ba277u; // fnv1a_32("self")
constant uint MOD_INVALID_ID = 0xFFFFFFFFu;

constant uint MOD_FLAG_ALLOW_BEFORE_COLON = 1u;

// 32-byte flat GPU module/import remapping rule (mirrors `ModRemapRule` in src/modules.rs 1:1).
struct ModRemapRule {
    uint key_hash;
    uint target_hash;
    uint seg_count;
    uint scope_start;
    uint scope_end;
    uint flags;
    uint _pad0;
    uint _pad1;
};

// 16-byte uniform parameter block (mirrors `ModRemapParams` in src/modules.rs 1:1).
struct ModRemapParams {
    uint num_tokens;
    uint num_rules;
    uint rule_ht_mask;
    uint _pad0;
};

// Strictly forward-striding scoped hash-table lookup returning the narrowest matching rule index
// for `(key_hash, seg_count)` covering token index `gid`, or `MOD_INVALID_ID` if none matches.
inline uint mod_rule_lookup(
    device const uint*         rule_ht_keys,
    device const uint*         rule_ht_ids,
    device const ModRemapRule* rules,
    uint                       ht_mask,
    uint                       num_rules,
    uint                       key_hash,
    uint                       seg_count,
    uint                       gid,
    bool                       before_single_colon
) {
    if (key_hash == 0u || num_rules == 0u) return MOD_INVALID_ID;
    uint slot = key_hash & ht_mask;
    uint best_id = MOD_INVALID_ID;
    uint best_span = 0xFFFFFFFFu;

    for (uint probe = 0u; probe <= ht_mask; probe++) {
        uint h = rule_ht_keys[slot];
        if (h == 0u) break;
        if (h == key_hash) {
            uint rid = rule_ht_ids[slot];
            if (rid < num_rules) {
                ModRemapRule r = rules[rid];
                if (r.seg_count == seg_count
                    && gid >= r.scope_start
                    && gid < r.scope_end) {
                    bool colon_ok = (!before_single_colon)
                        || (seg_count > 1u)
                        || ((r.flags & MOD_FLAG_ALLOW_BEFORE_COLON) != 0u);
                    if (colon_ok) {
                        uint span = r.scope_end - r.scope_start;
                        if (best_id == MOD_INVALID_ID || span < best_span) {
                            best_id = rid;
                            best_span = span;
                        }
                    }
                }
            }
        }
        slot = (slot + 1u) & ht_mask;
    }
    return best_id;
}

// --- Pass R1: Parallel module-path hashing, scoped lookup, and disjoint token marking ---

kernel void mod_remap_tokens(
    device const Token*        tokens         [[buffer(0)]],
    device const ModRemapRule* rules          [[buffer(1)]],
    device const uint*         rule_ht_keys   [[buffer(2)]],
    device const uint*         rule_ht_ids    [[buffer(3)]],
    device uint*               tok_actions    [[buffer(4)]],
    device uint*               tok_new_hashes [[buffer(5)]],
    device atomic_uint*        remapped_count [[buffer(6)]],
    constant ModRemapParams&   params         [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    uint num_tokens = params.num_tokens;
    if (gid >= num_tokens) return;

    Token first = tokens[gid];
    bool is_self_path = (first.kind == TOK_KW_SELF_VAL)
        && (gid + 2u < num_tokens)
        && (tokens[gid + 1u].kind == TOK_COLON_COLON)
        && (tokens[gid + 2u].kind == TOK_IDENT);

    if (first.kind != TOK_IDENT && !is_self_path) return;

    // Never start a remap directly after `.` (field/method access) or `::` (mid-path segment).
    // Guaranteed disjointness: every maximal `a::b::c` chain has a single unique start `gid`.
    if (gid > 0u) {
        uint prev_kind = tokens[gid - 1u].kind;
        if (prev_kind == TOK_DOT || prev_kind == TOK_COLON_COLON) return;
    }

    bool before_single_colon = (gid + 1u < num_tokens) && (tokens[gid + 1u].kind == TOK_COLON);

    uint first_hash = is_self_path ? MOD_HASH_SELF : first.data;
    uint path_hash = fnv1a_combine(MOD_PATH_SEED, first_hash);

    uint best_segs = 0u;
    uint best_target_hash = 0u;

    // Probe segment lengths 1..=MOD_MAX_SEGS strictly forward; longest match wins.
    if (!is_self_path) {
        uint rid1 = mod_rule_lookup(
            rule_ht_keys, rule_ht_ids, rules,
            params.rule_ht_mask, params.num_rules,
            path_hash, 1u, gid, before_single_colon
        );
        if (rid1 != MOD_INVALID_ID) {
            best_segs = 1u;
            best_target_hash = rules[rid1].target_hash;
        }
    }

    uint cur_pos = gid;
    for (uint seg = 2u; seg <= MOD_MAX_SEGS; seg++) {
        uint cc_pos = cur_pos + 1u;
        uint id_pos = cur_pos + 2u;
        if (id_pos >= num_tokens) break;
        if (tokens[cc_pos].kind != TOK_COLON_COLON) break;
        if (tokens[id_pos].kind != TOK_IDENT) break;

        path_hash = fnv1a_combine(path_hash, tokens[id_pos].data);
        cur_pos = id_pos;

        uint rid = mod_rule_lookup(
            rule_ht_keys, rule_ht_ids, rules,
            params.rule_ht_mask, params.num_rules,
            path_hash, seg, gid, false
        );
        if (rid != MOD_INVALID_ID) {
            best_segs = seg;
            best_target_hash = rules[rid].target_hash;
        }
    }

    if (best_segs == 0u) return;

    // Mark mathematically disjoint span `[gid .. gid + 2*best_segs - 1)`.
    tok_actions[gid] = MOD_ACT_RENAME;
    tok_new_hashes[gid] = best_target_hash;

    uint span_len = best_segs * 2u - 1u;
    for (uint k = 1u; k < span_len; k++) {
        tok_actions[gid + k] = MOD_ACT_DROP;
    }

    atomic_fetch_add_explicit(remapped_count, 1u, memory_order_relaxed);
}

// --- Pass R2: Convert per-token remap actions into 0/1 keep flags ---

kernel void mod_remap_keep_flags(
    device const uint* tok_actions [[buffer(0)]],
    device uint*       keep_flags  [[buffer(1)]],
    constant uint&     num_tokens  [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_tokens) return;
    keep_flags[gid] = (tok_actions[gid] == MOD_ACT_DROP) ? 0u : 1u;
}

// --- Pass R3: Stream-compact remapped tokens into dense output (zero atomics) ---

kernel void mod_remap_compact(
    device const Token* in_tokens      [[buffer(0)]],
    device const uint*  in_tok_hi32    [[buffer(1)]],
    device const uint*  tok_actions    [[buffer(2)]],
    device const uint*  tok_new_hashes [[buffer(3)]],
    device const uint*  keep_offsets   [[buffer(4)]],
    device Token*       out_tokens     [[buffer(5)]],
    device uint*        out_tok_hi32   [[buffer(6)]],
    constant uint&      num_tokens     [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_tokens) return;
    uint act = tok_actions[gid];
    if (act == MOD_ACT_DROP) return;

    Token tok = in_tokens[gid];
    uint hi32 = in_tok_hi32[gid];
    if (act == MOD_ACT_RENAME) {
        tok.kind = TOK_IDENT;
        tok.data = tok_new_hashes[gid];
        hi32 = 0u;
    }

    uint dst = keep_offsets[gid];
    out_tokens[dst] = tok;
    out_tok_hi32[dst] = hi32;
}
