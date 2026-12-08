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

