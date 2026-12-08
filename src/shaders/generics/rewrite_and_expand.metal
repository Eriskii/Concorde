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
