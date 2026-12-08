// GPU-parallel Token-Level Generics & Prefix-Sum/Gather Monomorphizer (Track 2).
//
// Transforms generic Rust token streams (`Token[]` + `tok_hi32[]`) into dense, concrete,
// monomorphized Rust tokens completely on the Apple Silicon GPU via:
//   - Pass M1 (mono_mark_generics / mono_scatter_generic_starts / mono_extract_generic_defs /
//              mono_mark_template_ranges / mono_non_template_flags / mono_compact_initial):
//       Parallel top-level generic `fn`/`struct`/`enum`/`impl` discovery, lock-free generic
//       symbol table construction, O(1)-per-def difference-array template range masking, and
//       prefix-sum stream compaction to extract the initial concrete token stream.
//   - Pass M2 (mono_discover_and_mark_sites / mono_enqueue_impls):
//       1 thread per token discovers turbofish (`id::<i64>`, `Pair::<i64, i64>`, `Maybe::<i64>::Some`)
//       and type-context (`Pair<i64, bool>`, nested `Boxed<Boxed<i64>>` with `>>` splitting)
//       instantiation sites, deduplicates into a persistent wait-free GPU open-addressing hash
//       table, and marks mathematically disjoint token rewrite/drop/split actions.
//   - Pass M3 (mono_actions_to_keep / mono_compact_rewritten):
//       Parallel prefix-sum stream compaction applying call/type-site rewrites to mangled hashes.
//   - Pass M4 (mono_calc_inst_sizes / mono_expand_insts):
//       Computes exact specialized token counts per newly discovered instantiation, prefix-sums
//       output offsets, and launches 1 GPU thread per expanded output token for O(1) index-mapped
//       parallel gather with definition renaming and generic type-parameter substitution.
//
// AGX Safety Rules strictly enforced throughout:
//   - Zero nullptr device pointers.
//   - Zero backwards-decrementing loops (all loops strictly forward-striding and bounded).
//   - Zero recursion.
//   - Zero `switch` on `uchar`.

constant uint MONO_MAX_TPARAMS   = 4u;
constant uint MONO_INVALID_U32   = 0xFFFFFFFFu;

constant uint GEN_KIND_FN        = 0u;
constant uint GEN_KIND_STRUCT    = 1u;
constant uint GEN_KIND_ENUM      = 2u;
constant uint GEN_KIND_IMPL      = 3u;

constant uint MONO_ACT_KEEP      = 0u;
constant uint MONO_ACT_DROP      = 1u;
constant uint MONO_ACT_RENAME    = 2u;
constant uint MONO_ACT_SPLIT_SHR = 3u;

constant uint MONO_SALT_DEF      = 0x5A5A5A5Au;
constant uint MONO_SALT_IMPL     = 0xA5A5A5A5u;

// 64-byte flat GPU descriptor for a top-level generic definition (mirrors `GenericDef` in generics.rs).
struct GenericDef {
    uint start_tok;
    uint end_tok;
    uint name_tok;
    uint name_hash;
    uint lt_tok;
    uint gt_tok;
    uint where_start;
    uint where_end;
    uint def_kind;
    uint param_count;
    uint owner_lt_tok;
    uint owner_gt_tok;
    uint param_hashes[4];
};

// 64-byte flat GPU record for a unique concrete instantiation (mirrors `InstantiationRecord` in generics.rs).
struct InstantiationRecord {
    uint generic_id;
    uint mangled_hash;
    uint arg_count;
    uint iter_discovered;
    uint arg_hashes[4];
    uint arg_tok_offsets[4];
    uint arg_tok_lens[4];
};

// 32-byte uniform parameter block for `mono_discover_and_mark_sites`.
struct MonoDiscoverParams {
    uint num_tokens;
    uint gen_sym_mask;
    uint inst_ht_mask;
    uint max_insts;
    uint iter_num;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// 32-byte uniform parameter block for `mono_enqueue_impls`.
struct MonoImplParams {
    uint prev_insts;
    uint new_insts;
    uint num_generic_defs;
    uint inst_ht_mask;
    uint max_insts;
    uint iter_num;
    uint _pad0;
    uint _pad1;
};

// 16-byte uniform parameter block for `mono_expand_insts`.
struct MonoExpandParams {
    uint prev_insts;
    uint new_insts;
    uint compacted_len;
    uint expanded_tok_count;
};

// --- Helper functions (strictly forward-striding, non-recursive, wait-free) ---

inline uint mono_compute_mangled_hash(uint base_hash, uint4 arg_hashes, uint arg_count) {
    uint h = base_hash;
    if (arg_count > 0u) h = fnv1a_combine(h, arg_hashes.x);
    if (arg_count > 1u) h = fnv1a_combine(h, arg_hashes.y);
    if (arg_count > 2u) h = fnv1a_combine(h, arg_hashes.z);
    if (arg_count > 3u) h = fnv1a_combine(h, arg_hashes.w);
    return h;
}

inline uint mono_compute_dedup_key(uint mangled_hash, uint generic_id, uint salt) {
    return fnv1a_combine(mangled_hash, (generic_id + 1u) ^ salt);
}

inline void mono_gen_sym_insert(
    device atomic_uint* sym_hashes,
    device uint*        sym_ids,
    uint sym_mask,
    uint key,
    uint val
) {
    if (key == 0u) return;
    uint slot = key & sym_mask;
    uint probes = 0u;
    uint max_steps = sym_mask + 64u;
    for (uint step = 0u; step < max_steps; step++) {
        uint expected = 0u;
        if (atomic_compare_exchange_weak_explicit(
                &sym_hashes[slot], &expected, key,
                memory_order_relaxed, memory_order_relaxed)) {
            sym_ids[slot] = val;
            return;
        }
        if (expected == 0u) {
            // Spurious LL/SC failure; retry the same slot.
            continue;
        }
        if (expected == key) {
            return;
        }
        probes++;
        if (probes > sym_mask) return;
        slot = (slot + 1u) & sym_mask;
    }
}

inline uint mono_gen_sym_lookup(
    device const uint* sym_hashes,
    device const uint* sym_ids,
    uint sym_mask,
    uint key
) {
    if (key == 0u) return MONO_INVALID_U32;
    uint slot = key & sym_mask;
    for (uint probe = 0u; probe <= sym_mask; probe++) {
        uint h = sym_hashes[slot];
        if (h == key) return sym_ids[slot];
        if (h == 0u) return MONO_INVALID_U32;
        slot = (slot + 1u) & sym_mask;
    }
    return MONO_INVALID_U32;
}

// Wait-free lock-free GPU open-addressing insert for unique concrete instantiations.
inline void mono_ht_insert(
    device atomic_uint*         inst_ht_keys,
    device uint*                inst_ht_ids,
    device InstantiationRecord* insts,
    device atomic_uint*         inst_counter,
    uint inst_ht_mask,
    uint max_insts,
    uint dedup_key,
    uint generic_id,
    uint mangled_hash,
    uint arg_count,
    uint iter_num,
    uint4 arg_hashes,
    uint4 arg_offsets,
    uint4 arg_lens
) {
    uint slot = dedup_key & inst_ht_mask;
    uint probes = 0u;
    uint max_steps = inst_ht_mask + 64u;
    for (uint step = 0u; step < max_steps; step++) {
        uint expected = 0u;
        if (atomic_compare_exchange_weak_explicit(
                &inst_ht_keys[slot], &expected, dedup_key,
                memory_order_relaxed, memory_order_relaxed)) {
            uint inst_id = atomic_fetch_add_explicit(inst_counter, 1u, memory_order_relaxed);
            if (inst_id < max_insts) {
                inst_ht_ids[slot] = inst_id;
                InstantiationRecord rec;
                rec.generic_id = generic_id;
                rec.mangled_hash = mangled_hash;
                rec.arg_count = arg_count;
                rec.iter_discovered = iter_num;
                rec.arg_hashes[0] = arg_hashes.x;
                rec.arg_hashes[1] = arg_hashes.y;
                rec.arg_hashes[2] = arg_hashes.z;
                rec.arg_hashes[3] = arg_hashes.w;
                rec.arg_tok_offsets[0] = arg_offsets.x;
                rec.arg_tok_offsets[1] = arg_offsets.y;
                rec.arg_tok_offsets[2] = arg_offsets.z;
                rec.arg_tok_offsets[3] = arg_offsets.w;
                rec.arg_tok_lens[0] = arg_lens.x;
                rec.arg_tok_lens[1] = arg_lens.y;
                rec.arg_tok_lens[2] = arg_lens.z;
                rec.arg_tok_lens[3] = arg_lens.w;
                insts[inst_id] = rec;
            }
            return;
        }
        if (expected == 0u) {
            // Spurious LL/SC failure; retry the same slot.
            continue;
        }
        if (expected == dedup_key) {
            // Already registered by another thread or an earlier fixpoint iteration.
            return;
        }
        probes++;
        if (probes > inst_ht_mask) return;
        slot = (slot + 1u) & inst_ht_mask;
    }
}

// Compute the 3 sorted, non-overlapping skipped half-open intervals relative to `d.start_tok`:
//   [s0_beg, s0_end), [s1_beg, s1_end), [s2_beg, s2_end)
// Returns uint4(raw_len, skip0, skip1, skip2) and writes interval starts via thread refs.
inline uint4 mono_def_skip_layout(
    GenericDef d,
    thread uint& s0_beg,
    thread uint& s1_beg,
    thread uint& s2_beg
) {
    uint raw_len = (d.end_tok > d.start_tok) ? (d.end_tok - d.start_tok) : 0u;
    uint skip0 = 0u;
    uint skip1 = 0u;
    uint skip2 = 0u;

    s0_beg = raw_len;
    if (d.lt_tok != MONO_INVALID_U32 && d.gt_tok != MONO_INVALID_U32
        && d.lt_tok >= d.start_tok && d.gt_tok >= d.lt_tok && d.gt_tok < d.end_tok) {
        s0_beg = d.lt_tok - d.start_tok;
        skip0 = d.gt_tok - d.lt_tok + 1u;
    }
    uint s0_end = s0_beg + skip0;

    s1_beg = s0_end;
    if (d.owner_lt_tok != MONO_INVALID_U32 && d.owner_gt_tok != MONO_INVALID_U32
        && d.owner_lt_tok >= d.start_tok && d.owner_gt_tok >= d.owner_lt_tok
        && d.owner_gt_tok < d.end_tok) {
        uint cand_beg = d.owner_lt_tok - d.start_tok;
        if (cand_beg >= s0_end) {
            s1_beg = cand_beg;
            skip1 = d.owner_gt_tok - d.owner_lt_tok + 1u;
        }
    }
    uint s1_end = s1_beg + skip1;

    s2_beg = raw_len;
    if (d.where_start != MONO_INVALID_U32 && d.where_end != MONO_INVALID_U32
        && d.where_start >= d.start_tok && d.where_end > d.where_start
        && d.where_end <= d.end_tok) {
        uint cand_beg = d.where_start - d.start_tok;
        if (cand_beg >= s1_end) {
            s2_beg = cand_beg;
            skip2 = d.where_end - d.where_start;
        }
    }

    return uint4(raw_len, skip0, skip1, skip2);
}

// --- Helper Kernel: Standalone brace depth deltas (namespaced to avoid collision) ---

kernel void mono_brace_depth_deltas(
    device const Token* tokens     [[buffer(0)]],
    device uint*        deltas     [[buffer(1)]],
    constant uint&      num_tokens [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_tokens) return;
    uint k = tokens[gid].kind;
    deltas[gid] = (k == TOK_LBRACE) ? 1u : ((k == TOK_RBRACE) ? 0xFFFFFFFFu : 0u);
}

// --- Pass M1A: Mark top-level generic `fn`/`struct`/`enum`/`impl` declarations ---

kernel void mono_mark_generics(
    device const Token* tokens      [[buffer(0)]],
    device const uint*  brace_depth [[buffer(1)]],
    device uint*        gen_flags   [[buffer(2)]],
    constant uint&      num_tokens  [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_tokens) return;
    uint flag = 0u;
    if (brace_depth[gid] == 0u) {
        uint k = tokens[gid].kind;
        if (k == TOK_KW_FN || k == TOK_KW_STRUCT || k == TOK_KW_ENUM) {
            if (gid + 2u < num_tokens
                && tokens[gid + 1u].kind == TOK_IDENT
                && tokens[gid + 2u].kind == TOK_LT) {
                flag = 1u;
            }
        } else if (k == TOK_KW_IMPL) {
            if (gid + 1u < num_tokens && tokens[gid + 1u].kind == TOK_LT) {
                flag = 1u;
            }
        }
    }
    gen_flags[gid] = flag;
}

// --- Pass M1B: Scatter marked generic keyword token indices ---

kernel void mono_scatter_generic_starts(
    device const uint* gen_flags   [[buffer(0)]],
    device const uint* gen_indices [[buffer(1)]],
    device uint*       gen_kw_toks [[buffer(2)]],
    constant uint&     num_tokens  [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_tokens) return;
    if (gen_flags[gid] != 0u) {
        gen_kw_toks[gen_indices[gid]] = gid;
    }
}

// --- Pass M1C: Parse generic definitions in parallel & build lock-free generic symbol table ---

kernel void mono_extract_generic_defs(
    device const Token* tokens           [[buffer(0)]],
    device const uint*  brace_depth      [[buffer(1)]],
    device const uint*  gen_kw_toks      [[buffer(2)]],
    device GenericDef*  generic_defs     [[buffer(3)]],
    device atomic_uint* gen_sym_hashes   [[buffer(4)]],
    device uint*        gen_sym_ids      [[buffer(5)]],
    device atomic_uint* meta_counters    [[buffer(6)]],
    constant uint&      num_tokens       [[buffer(7)]],
    constant uint&      num_generic_defs [[buffer(8)]],
    constant uint&      gen_sym_mask     [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_generic_defs) return;

    uint kw_tok = gen_kw_toks[gid];
    uint kw_kind = tokens[kw_tok].kind;

    // Include immediately preceding top-level `pub` so stripping/expanding never leaves dangling `pub`.
    uint start_tok = kw_tok;
    if (kw_tok > 0u) {
        uint prev_idx = kw_tok - 1u;
        if (tokens[prev_idx].kind == TOK_KW_PUB && brace_depth[prev_idx] == 0u) {
            start_tok = prev_idx;
        }
    }

    uint def_kind = GEN_KIND_FN;
    if (kw_kind == TOK_KW_STRUCT) def_kind = GEN_KIND_STRUCT;
    else if (kw_kind == TOK_KW_ENUM) def_kind = GEN_KIND_ENUM;
    else if (kw_kind == TOK_KW_IMPL) def_kind = GEN_KIND_IMPL;

    uint name_tok = kw_tok;
    uint lt_tok = kw_tok;
    if (def_kind == GEN_KIND_IMPL) {
        lt_tok = kw_tok + 1u;
    } else {
        name_tok = kw_tok + 1u;
        lt_tok = kw_tok + 2u;
    }

    // Parse generic parameter list `< T0, T1, ... >` with strictly forward-striding scan.
    uint gt_tok = MONO_INVALID_U32;
    uint param_count = 0u;
    uint param_hashes[4] = { 0u, 0u, 0u, 0u };
    uint angle_depth = 1u;
    bool expect_param = true;
    bool too_many_params = false;

    for (uint p = lt_tok + 1u; p < num_tokens; p++) {
        uint tk = tokens[p].kind;
        if (tk == TOK_LT) {
            angle_depth++;
            expect_param = false;
        } else if (tk == TOK_GT) {
            angle_depth--;
            if (angle_depth == 0u) {
                gt_tok = p;
                break;
            }
        } else if (tk == TOK_SHR) {
            if (angle_depth <= 2u) {
                gt_tok = p;
                break;
            }
            angle_depth -= 2u;
        } else if (angle_depth == 1u) {
            if (tk == TOK_COMMA) {
                expect_param = true;
            } else if (tk == TOK_APOSTROPHE) {
                // Skip lifetime parameter `'a`.
                expect_param = false;
            } else if (tk == TOK_IDENT && expect_param) {
                if (param_count < MONO_MAX_TPARAMS) {
                    param_hashes[param_count] = tokens[p].data;
                    param_count++;
                } else {
                    too_many_params = true;
                }
                expect_param = false;
            } else {
                expect_param = false;
            }
        }
    }

    if (gt_tok == MONO_INVALID_U32 || param_count == 0u || too_many_params) {
        atomic_store_explicit(&meta_counters[1], ERR_GENERIC_ERROR, memory_order_relaxed);
        GenericDef bad;
        bad.start_tok = kw_tok;
        bad.end_tok = kw_tok;
        bad.name_tok = kw_tok;
        bad.name_hash = 0u;
        bad.lt_tok = MONO_INVALID_U32;
        bad.gt_tok = MONO_INVALID_U32;
        bad.where_start = MONO_INVALID_U32;
        bad.where_end = MONO_INVALID_U32;
        bad.def_kind = def_kind;
        bad.param_count = 0u;
        bad.owner_lt_tok = MONO_INVALID_U32;
        bad.owner_gt_tok = MONO_INVALID_U32;
        for (uint k = 0u; k < 4u; k++) bad.param_hashes[k] = 0u;
        generic_defs[gid] = bad;
        return;
    }

    uint owner_lt_tok = MONO_INVALID_U32;
    uint owner_gt_tok = MONO_INVALID_U32;
    uint scan_start = gt_tok + 1u;

    if (def_kind == GEN_KIND_IMPL) {
        // Support BOTH `impl<T> TypeName<T> { ... }` AND `impl<T> TraitName[<...>] for TypeName<T> { ... }`
        if (scan_start < num_tokens && tokens[scan_start].kind == TOK_IDENT) {
            uint p = scan_start + 1u;
            if (p < num_tokens && tokens[p].kind == TOK_LT) {
                uint td = 1u;
                for (uint q = p + 1u; q < num_tokens; q++) {
                    uint tk = tokens[q].kind;
                    if (tk == TOK_LT) {
                        td++;
                    } else if (tk == TOK_GT) {
                        td--;
                        if (td == 0u) {
                            p = q + 1u;
                            break;
                        }
                    } else if (tk == TOK_SHR) {
                        if (td <= 2u) {
                            p = q + 1u;
                            break;
                        }
                        td -= 2u;
                    }
                }
            }
            if (p < num_tokens && tokens[p].kind == TOK_KW_FOR) {
                scan_start = p + 1u;
            }
        }
        if (scan_start < num_tokens && tokens[scan_start].kind == TOK_IDENT) {
            name_tok = scan_start;
            scan_start++;
            if (scan_start < num_tokens && tokens[scan_start].kind == TOK_LT) {
                owner_lt_tok = scan_start;
                uint od = 1u;
                for (uint p = owner_lt_tok + 1u; p < num_tokens; p++) {
                    uint tk = tokens[p].kind;
                    if (tk == TOK_LT) {
                        od++;
                    } else if (tk == TOK_GT) {
                        od--;
                        if (od == 0u) {
                            owner_gt_tok = p;
                            scan_start = p + 1u;
                            break;
                        }
                    } else if (tk == TOK_SHR) {
                        if (od <= 2u) {
                            owner_gt_tok = p;
                            scan_start = p + 1u;
                            break;
                        }
                        od -= 2u;
                    }
                }
            }
        }
    }

    uint name_hash = (name_tok < num_tokens && tokens[name_tok].kind == TOK_IDENT)
        ? tokens[name_tok].data
        : 0u;

    // Locate optional `where` clause, opening `{` (or `;` for tuple/unit structs), and closing `}`.
    // Track paren/bracket nesting so `;` inside array types like `struct Arr<T>([T; 4]);` is ignored.
    uint where_start = MONO_INVALID_U32;
    uint where_end = MONO_INVALID_U32;
    uint body_tok = MONO_INVALID_U32;
    uint end_tok = num_tokens;
    bool ended_with_semi = false;
    uint paren_depth = 0u;
    uint bracket_depth = 0u;

    for (uint p = scan_start; p < num_tokens; p++) {
        if (brace_depth[p] != 0u) continue;
        uint tk = tokens[p].kind;
        if (tk == TOK_LPAREN) {
            paren_depth++;
            continue;
        } else if (tk == TOK_RPAREN) {
            if (paren_depth > 0u) paren_depth--;
            continue;
        } else if (tk == TOK_LBRACKET) {
            bracket_depth++;
            continue;
        } else if (tk == TOK_RBRACKET) {
            if (bracket_depth > 0u) bracket_depth--;
            continue;
        }
        if (paren_depth != 0u || bracket_depth != 0u) continue;

        if (tk == TOK_KW_WHERE && where_start == MONO_INVALID_U32) {
            where_start = p;
        } else if (tk == TOK_LBRACE) {
            body_tok = p;
            if (where_start != MONO_INVALID_U32) where_end = p;
            break;
        } else if (tk == TOK_SEMI && def_kind == GEN_KIND_STRUCT) {
            if (where_start != MONO_INVALID_U32) where_end = p;
            end_tok = p + 1u;
            ended_with_semi = true;
            break;
        }
    }

    if (!ended_with_semi && body_tok != MONO_INVALID_U32) {
        for (uint q = body_tok + 1u; q < num_tokens; q++) {
            if (tokens[q].kind == TOK_RBRACE && brace_depth[q] == 1u) {
                end_tok = q + 1u;
                break;
            }
        }
    }

    GenericDef d;
    d.start_tok = start_tok;
    d.end_tok = end_tok;
    d.name_tok = name_tok;
    d.name_hash = name_hash;
    d.lt_tok = lt_tok;
    d.gt_tok = gt_tok;
    d.where_start = where_start;
    d.where_end = where_end;
    d.def_kind = def_kind;
    d.param_count = param_count;
    d.owner_lt_tok = owner_lt_tok;
    d.owner_gt_tok = owner_gt_tok;
    for (uint k = 0u; k < 4u; k++) {
        d.param_hashes[k] = param_hashes[k];
    }
    generic_defs[gid] = d;

    if (def_kind == GEN_KIND_IMPL) {
        atomic_fetch_add_explicit(&meta_counters[0], 1u, memory_order_relaxed);
    } else if (name_hash != 0u) {
        mono_gen_sym_insert(gen_sym_hashes, gen_sym_ids, gen_sym_mask, name_hash, gid);
    }
}

// --- Pass M1D: O(1)-per-def difference-array range marking for generic templates ---

kernel void mono_mark_template_ranges(
    device const GenericDef* generic_defs     [[buffer(0)]],
    device atomic_uint*      template_diff    [[buffer(1)]],
    constant uint&           num_generic_defs [[buffer(2)]],
    constant uint&           num_tokens       [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_generic_defs) return;
    GenericDef d = generic_defs[gid];
    if (d.start_tok < d.end_tok && d.start_tok < num_tokens) {
        atomic_fetch_add_explicit(&template_diff[d.start_tok], 1u, memory_order_relaxed);
        if (d.end_tok < num_tokens) {
            atomic_fetch_add_explicit(&template_diff[d.end_tok], 0xFFFFFFFFu, memory_order_relaxed);
        }
    }
}

// --- Pass M1E: Convert exclusive template depth + diff into non-template keep flags ---

kernel void mono_non_template_flags(
    device const uint* template_depth [[buffer(0)]],
    device const uint* template_diff  [[buffer(1)]],
    device uint*       non_tmpl_flags [[buffer(2)]],
    constant uint&     num_tokens     [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_tokens) return;
    uint inclusive = template_depth[gid] + template_diff[gid];
    non_tmpl_flags[gid] = (inclusive == 0u) ? 1u : 0u;
}

// --- Pass M1F: Compact initial concrete tokens (stripping generic templates) ---

kernel void mono_compact_initial(
    device const Token* orig_tokens      [[buffer(0)]],
    device const uint*  orig_tok_hi32    [[buffer(1)]],
    device const uint*  non_tmpl_flags   [[buffer(2)]],
    device const uint*  non_tmpl_offsets [[buffer(3)]],
    device Token*       out_tokens       [[buffer(4)]],
    device uint*        out_tok_hi32     [[buffer(5)]],
    constant uint&      num_tokens       [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_tokens) return;
    if (non_tmpl_flags[gid] != 0u) {
        uint dst = non_tmpl_offsets[gid];
        out_tokens[dst] = orig_tokens[gid];
        out_tok_hi32[dst] = orig_tok_hi32[gid];
    }
}

// --- Pass M2: Discover concrete instantiation sites in parallel, dedup on GPU, mark rewrites ---

kernel void mono_discover_and_mark_sites(
    device const Token*         tokens          [[buffer(0)]],
    device const GenericDef*    generic_defs    [[buffer(1)]],
    device const uint*          gen_sym_hashes  [[buffer(2)]],
    device const uint*          gen_sym_ids     [[buffer(3)]],
    device atomic_uint*         inst_ht_keys    [[buffer(4)]],
    device uint*                inst_ht_ids     [[buffer(5)]],
    device InstantiationRecord* insts           [[buffer(6)]],
    device atomic_uint*         inst_counter    [[buffer(7)]],
    device uint*                tok_actions     [[buffer(8)]],
    device uint*                tok_new_hashes  [[buffer(9)]],
    device atomic_uint*         sites_rewritten [[buffer(10)]],
    constant MonoDiscoverParams& params         [[buffer(11)]],
    uint i [[thread_position_in_grid]]
) {
    uint num_tokens = params.num_tokens;
    if (i >= num_tokens) return;

    Token tok = tokens[i];
    if (tok.kind != TOK_IDENT) return;

    uint gen_id = mono_gen_sym_lookup(gen_sym_hashes, gen_sym_ids, params.gen_sym_mask, tok.data);
    if (gen_id == MONO_INVALID_U32) return;

    GenericDef def = generic_defs[gen_id];
    if (def.param_count == 0u || def.param_count > MONO_MAX_TPARAMS) return;

    // Match turbofish `Name::<...>` (valid for fn/struct/enum) or type-context `Name<...>` (struct/enum).
    uint p = i + 1u;
    if (p + 1u < num_tokens
        && tokens[p].kind == TOK_COLON_COLON
        && tokens[p + 1u].kind == TOK_LT) {
        p = i + 3u;
    } else if (def.def_kind != GEN_KIND_FN && p < num_tokens && tokens[p].kind == TOK_LT) {
        p = i + 2u;
    } else {
        return;
    }

    // Parse flat (innermost) single-ident concrete type arguments.
    // Nested generic args like `Boxed<Boxed<i64>>` fail here at the outer `Boxed` because the inner
    // `Boxed` is followed by `<` (not `,`/`>`/`>>`), so the inner `Boxed<i64>` reduces first and
    // splits `>>` into `>`, exposing `Boxed<Boxed__i64>` for the next fixpoint iteration.
    uint4 arg_hashes = uint4(0u);
    uint4 arg_offsets = uint4(0u);
    uint4 arg_lens = uint4(0u);
    uint parsed = 0u;
    uint close_tok = MONO_INVALID_U32;
    bool close_is_shr = false;

    for (uint a = 0u; a < MONO_MAX_TPARAMS; a++) {
        if (p >= num_tokens) return;
        Token atok = tokens[p];
        if (atok.kind != TOK_IDENT) return;

        if (parsed == 0u) {
            arg_hashes.x = atok.data;
            arg_offsets.x = atok.offset;
            arg_lens.x = atok.len;
        } else if (parsed == 1u) {
            arg_hashes.y = atok.data;
            arg_offsets.y = atok.offset;
            arg_lens.y = atok.len;
        } else if (parsed == 2u) {
            arg_hashes.z = atok.data;
            arg_offsets.z = atok.offset;
            arg_lens.z = atok.len;
        } else {
            arg_hashes.w = atok.data;
            arg_offsets.w = atok.offset;
            arg_lens.w = atok.len;
        }
        parsed++;
        p++;

        if (p >= num_tokens) return;
        uint sep = tokens[p].kind;
        if (sep == TOK_COMMA) {
            p++;
            // Optional trailing comma before `>` or `>>`.
            if (p < num_tokens && (tokens[p].kind == TOK_GT || tokens[p].kind == TOK_SHR)) {
                close_tok = p;
                close_is_shr = (tokens[p].kind == TOK_SHR);
                break;
            }
            if (parsed >= def.param_count) return;
        } else if (sep == TOK_GT) {
            close_tok = p;
            close_is_shr = false;
            break;
        } else if (sep == TOK_SHR) {
            close_tok = p;
            close_is_shr = true;
            break;
        } else {
            return;
        }
    }

    if (close_tok == MONO_INVALID_U32 || parsed != def.param_count) return;

    uint mangled = mono_compute_mangled_hash(def.name_hash, arg_hashes, parsed);
    uint dedup_key = mono_compute_dedup_key(mangled, gen_id, MONO_SALT_DEF);

    mono_ht_insert(
        inst_ht_keys,
        inst_ht_ids,
        insts,
        inst_counter,
        params.inst_ht_mask,
        params.max_insts,
        dedup_key,
        gen_id,
        mangled,
        parsed,
        params.iter_num,
        arg_hashes,
        arg_offsets,
        arg_lens
    );

    // Mark rewrite/drop/split actions across the mathematically disjoint span [i ..= close_tok].
    tok_actions[i] = MONO_ACT_RENAME;
    tok_new_hashes[i] = mangled;
    uint drop_end = close_is_shr ? close_tok : (close_tok + 1u);
    for (uint j = i + 1u; j < drop_end; j++) {
        tok_actions[j] = MONO_ACT_DROP;
    }
    if (close_is_shr) {
        tok_actions[close_tok] = MONO_ACT_SPLIT_SHR;
    }

    atomic_fetch_add_explicit(sites_rewritten, 1u, memory_order_relaxed);
}

// --- Pass M2B (conditional): Auto-enqueue `impl<T> Type<T>` blocks for newly instantiated structs/enums ---

kernel void mono_enqueue_impls(
    device const GenericDef*    generic_defs [[buffer(0)]],
    device atomic_uint*         inst_ht_keys [[buffer(1)]],
    device uint*                inst_ht_ids  [[buffer(2)]],
    device InstantiationRecord* insts        [[buffer(3)]],
    device atomic_uint*         inst_counter [[buffer(4)]],
    constant MonoImplParams&    params       [[buffer(5)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= params.new_insts) return;
    uint inst_idx = params.prev_insts + idx;
    if (inst_idx >= params.max_insts) return;

    InstantiationRecord rec = insts[inst_idx];
    GenericDef def = generic_defs[rec.generic_id];
    if (def.def_kind != GEN_KIND_STRUCT && def.def_kind != GEN_KIND_ENUM) return;

    uint4 arg_hashes = uint4(rec.arg_hashes[0], rec.arg_hashes[1], rec.arg_hashes[2], rec.arg_hashes[3]);
    uint4 arg_offsets = uint4(rec.arg_tok_offsets[0], rec.arg_tok_offsets[1], rec.arg_tok_offsets[2], rec.arg_tok_offsets[3]);
    uint4 arg_lens = uint4(rec.arg_tok_lens[0], rec.arg_tok_lens[1], rec.arg_tok_lens[2], rec.arg_tok_lens[3]);

    for (uint g = 0u; g < params.num_generic_defs; g++) {
        GenericDef cand = generic_defs[g];
        if (cand.def_kind == GEN_KIND_IMPL
            && cand.name_hash == def.name_hash
            && cand.param_count == rec.arg_count) {
            uint dedup_key = mono_compute_dedup_key(rec.mangled_hash, g, MONO_SALT_IMPL);
            mono_ht_insert(
                inst_ht_keys,
                inst_ht_ids,
                insts,
                inst_counter,
                params.inst_ht_mask,
                params.max_insts,
                dedup_key,
                g,
                rec.mangled_hash,
                rec.arg_count,
                params.iter_num,
                arg_hashes,
                arg_offsets,
                arg_lens
            );
        }
    }
}

// --- Pass M3A: Convert per-token rewrite actions into 0/1 keep flags ---

kernel void mono_actions_to_keep(
    device const uint* tok_actions [[buffer(0)]],
    device uint*       keep_flags  [[buffer(1)]],
    constant uint&     num_tokens  [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_tokens) return;
    keep_flags[gid] = (tok_actions[gid] == MONO_ACT_DROP) ? 0u : 1u;
}

// --- Pass M3B: Stream-compact rewritten concrete tokens into dense output ---

kernel void mono_compact_rewritten(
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
    if (act == MONO_ACT_DROP) return;

    Token tok = in_tokens[gid];
    uint hi32 = in_tok_hi32[gid];
    if (act == MONO_ACT_RENAME) {
        tok.data = tok_new_hashes[gid];
        hi32 = 0u;
    } else if (act == MONO_ACT_SPLIT_SHR) {
        tok.kind = TOK_GT;
        tok.offset = tok.offset + 1u;
        tok.len = 1u;
        tok.data = 0u;
        hi32 = 0u;
    }

    uint dst = keep_offsets[gid];
    out_tokens[dst] = tok;
    out_tok_hi32[dst] = hi32;
}

// --- Pass M4A: Compute exact specialized token count for each newly discovered instantiation ---

kernel void mono_calc_inst_sizes(
    device const GenericDef*          generic_defs [[buffer(0)]],
    device const InstantiationRecord* insts        [[buffer(1)]],
    device uint*                      inst_sizes   [[buffer(2)]],
    constant uint&                    prev_insts   [[buffer(3)]],
    constant uint&                    new_insts    [[buffer(4)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= new_insts) return;
    InstantiationRecord rec = insts[prev_insts + idx];
    GenericDef d = generic_defs[rec.generic_id];

    uint s0_beg = 0u;
    uint s1_beg = 0u;
    uint s2_beg = 0u;
    uint4 layout = mono_def_skip_layout(d, s0_beg, s1_beg, s2_beg);
    uint raw_len = layout.x;
    uint total_skip = layout.y + layout.z + layout.w;
    inst_sizes[idx] = (raw_len > total_skip) ? (raw_len - total_skip) : 0u;
}

// --- Pass M4B: 1-thread-per-output-token parallel gather & substitution expansion ---

kernel void mono_expand_insts(
    device const Token*               orig_tokens      [[buffer(0)]],
    device const uint*                orig_tok_hi32    [[buffer(1)]],
    device const GenericDef*          generic_defs     [[buffer(2)]],
    device const InstantiationRecord* insts            [[buffer(3)]],
    device const uint*                inst_out_offsets [[buffer(4)]],
    device Token*                     out_tokens       [[buffer(5)]],
    device uint*                      out_tok_hi32     [[buffer(6)]],
    constant MonoExpandParams&        params           [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= params.expanded_tok_count || params.new_insts == 0u) return;

    // Strictly forward-striding upper-bound binary search: find largest `lo` in [0, new_insts)
    // such that inst_out_offsets[lo] <= gid.
    uint lo = 0u;
    uint hi = params.new_insts;
    for (uint step = 0u; step < 32u; step++) {
        if (lo + 1u >= hi) break;
        uint mid = (lo + hi) >> 1u;
        if (inst_out_offsets[mid] <= gid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    uint out_idx = gid - inst_out_offsets[lo];
    InstantiationRecord rec = insts[params.prev_insts + lo];
    GenericDef d = generic_defs[rec.generic_id];

    // O(1) exact inverse mapping from compacted output index to original template token index.
    uint s0_beg = 0u;
    uint s1_beg = 0u;
    uint s2_beg = 0u;
    uint4 layout = mono_def_skip_layout(d, s0_beg, s1_beg, s2_beg);

    uint rel = out_idx;
    if (rel >= s0_beg) rel += layout.y;
    if (rel >= s1_beg) rel += layout.z;
    if (rel >= s2_beg) rel += layout.w;
    uint src_tok = d.start_tok + rel;

    Token tok = orig_tokens[src_tok];
    uint hi32 = orig_tok_hi32[src_tok];

    if (src_tok == d.name_tok) {
        // Rename the generic definition (`fn`/`struct`/`enum`/`impl` target) to its mangled hash.
        tok.data = rec.mangled_hash;
        hi32 = 0u;
    } else if (tok.kind == TOK_IDENT) {
        // Never substitute a field name directly after `.` (e.g., `x.T`).
        bool after_dot = false;
        if (src_tok > d.start_tok) {
            uint prev_idx = src_tok - 1u;
            after_dot = (orig_tokens[prev_idx].kind == TOK_DOT);
        }
        if (!after_dot) {
            for (uint k = 0u; k < d.param_count; k++) {
                if (tok.data == d.param_hashes[k]) {
                    tok.kind = TOK_IDENT;
                    tok.offset = rec.arg_tok_offsets[k];
                    tok.len = rec.arg_tok_lens[k];
                    tok.data = rec.arg_hashes[k];
                    hi32 = 0u;
                    break;
                }
            }
        }
    }

    uint dst = params.compacted_len + gid;
    out_tokens[dst] = tok;
    out_tok_hi32[dst] = hi32;
}
