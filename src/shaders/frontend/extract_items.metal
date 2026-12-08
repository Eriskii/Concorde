kernel void fe_extract_structs(
    device const Token*    tokens            [[buffer(0)]],
    device StructDef*      structs           [[buffer(1)]],
    device FieldDef*       fields            [[buffer(2)]],
    device const uint*     struct_sym_hashes [[buffer(3)]],
    device const uint*     struct_sym_ids    [[buffer(4)]],
    device const uint*     enum_sym_hashes   [[buffer(5)]],
    device const uint*     enum_sym_ids      [[buffer(6)]],
    device const ConstDef* consts            [[buffer(7)]],
    device const uint*     const_sym_hashes  [[buffer(8)]],
    device const uint*     const_sym_ids     [[buffer(9)]],
    constant FeParams&     params            [[buffer(10)]],
    uint sid [[thread_position_in_grid]]
) {
    if (sid >= params.num_structs) return;

    StructDef s = structs[sid];
    if (s.error_code != ERR_NONE) return;

    uint p = s.name_tok + 1u;
    uint end = s.end_tok;
    while (p < end && tokens[p].kind != TOK_LBRACE && tokens[p].kind != TOK_LPAREN && tokens[p].kind != TOK_SEMI) p++;
    if (p >= end || tokens[p].kind == TOK_SEMI) {
        // Unit struct `struct Foo;`
        s.field_count = 0u;
        s.byte_size = 8u;
        structs[sid] = s;
        return;
    }

    uint fcount = 0u;
    uint off = 0u;
    uint err = ERR_NONE;
    TypeDesc no_self = fe_ty_unknown();

    if (tokens[p].kind == TOK_LPAREN) {
        // Tuple struct: `struct Name(T0, T1, ...);`
        p++; // consume `(`
        while (p < end && tokens[p].kind != TOK_RPAREN && err == ERR_NONE) {
            if (tokens[p].kind == TOK_KW_PUB) p++;
            if (p >= end || tokens[p].kind == TOK_RPAREN) break;
            TypeDesc fty = fe_parse_type(
                tokens, p, end,
                struct_sym_hashes, struct_sym_ids, params.struct_sym_mask,
                enum_sym_hashes, enum_sym_ids, params.enum_sym_mask,
                consts, const_sym_hashes, const_sym_ids, params.const_sym_mask,
                no_self, err
            );
            if (err != ERR_NONE) break;
            if (fcount >= FE_MAX_STRUCT_FIELDS) { err = ERR_STACK_OVERFLOW; break; }
            FieldDef fd;
            fd.name_hash = 0x80000000u | fcount;
            fd.byte_offset = off;
            fd.field_idx = fcount;
            fd.pad = 0u;
            fd.ty = fty;
            fields[s.field_start + fcount] = fd;
            fcount++;
            off += 8u;
            if (p < end && tokens[p].kind == TOK_COMMA) p++;
        }
        s.field_count = fcount;
        s.byte_size = (off >= 8u) ? off : 8u;
        s.error_code = err;
        structs[sid] = s;
        return;
    }

    p++; // consume `{`

    while (p < end && tokens[p].kind != TOK_RBRACE && err == ERR_NONE) {
        if (tokens[p].kind == TOK_KW_PUB) p++;
        if (p >= end || tokens[p].kind == TOK_RBRACE) break;
        if (tokens[p].kind != TOK_IDENT) { err = ERR_SYNTAX; break; }
        uint fhash = tokens[p].data;
        p++;
        if (p >= end || tokens[p].kind != TOK_COLON) { err = ERR_SYNTAX; break; }
        p++; // consume `:`

        TypeDesc fty = fe_parse_type(
            tokens, p, end,
            struct_sym_hashes, struct_sym_ids, params.struct_sym_mask,
            enum_sym_hashes, enum_sym_ids, params.enum_sym_mask,
            consts, const_sym_hashes, const_sym_ids, params.const_sym_mask,
            no_self, err
        );
        if (err != ERR_NONE) break;

        if (fcount >= FE_MAX_STRUCT_FIELDS) { err = ERR_STACK_OVERFLOW; break; }
        FieldDef fd;
        fd.name_hash = fhash;
        fd.byte_offset = off;
        fd.field_idx = fcount;
        fd.pad = 0u;
        fd.ty = fty;
        fields[s.field_start + fcount] = fd;
        fcount++;
        off += 8u; // preliminary offset; refined in `fe_finalize_layouts` for nested aggregates

        if (p < end && tokens[p].kind == TOK_COMMA) p++;
    }

    s.field_count = fcount;
    s.byte_size = (off >= 8u) ? off : 8u;
    s.error_code = err;
    structs[sid] = s;
}

// Pass A2: Extract enum variants in parallel and register `Enum::Variant` in `variant_sym`.
kernel void fe_extract_enums(
    device const Token*    tokens             [[buffer(0)]],
    device EnumDef*        enums              [[buffer(1)]],
    device VariantDef*     variants           [[buffer(2)]],
    device const uint*     struct_sym_hashes  [[buffer(3)]],
    device const uint*     struct_sym_ids     [[buffer(4)]],
    device const uint*     enum_sym_hashes    [[buffer(5)]],
    device const uint*     enum_sym_ids       [[buffer(6)]],
    device atomic_uint*    variant_sym_hashes [[buffer(7)]],
    device uint*           variant_sym_ids    [[buffer(8)]],
    device const ConstDef* consts             [[buffer(9)]],
    device const uint*     const_sym_hashes   [[buffer(10)]],
    device const uint*     const_sym_ids      [[buffer(11)]],
    constant FeParams&     params             [[buffer(12)]],
    uint eid [[thread_position_in_grid]]
) {
    if (eid >= params.num_enums) return;

    EnumDef e = enums[eid];
    if (e.error_code != ERR_NONE) return;

    uint p = e.name_tok + 1u;
    uint end = e.end_tok;
    while (p < end && tokens[p].kind != TOK_LBRACE) p++;
    if (p >= end) {
        e.error_code = ERR_SYNTAX;
        enums[eid] = e;
        return;
    }
    p++; // consume `{`

    uint vcount = 0u;
    uint next_tag = 0u;
    uint max_sz = 8u;
    uint err = ERR_NONE;
    TypeDesc no_self = fe_ty_unknown();

    while (p < end && tokens[p].kind != TOK_RBRACE && err == ERR_NONE) {
        if (tokens[p].kind != TOK_IDENT) { err = ERR_SYNTAX; break; }
        uint vhash = tokens[p].data;
        p++;

        if (vcount >= FE_MAX_ENUM_VARIANTS) { err = ERR_STACK_OVERFLOW; break; }

        VariantDef v;
        v.enum_id = eid;
        v.tag = next_tag;
        v.name_hash = vhash;
        v.field_count = 0u;
        for (uint k = 0u; k < FE_MAX_VARIANT_FIELDS; k++) {
            v.field_offsets[k] = 0u;
            v.field_tys[k] = fe_ty_unknown();
        }

        uint voff = 8u; // offset 0 reserved for discriminant tag
        if (p < end && tokens[p].kind == TOK_LPAREN) {
            p++; // consume `(`
            while (p < end && tokens[p].kind != TOK_RPAREN && err == ERR_NONE) {
                if (v.field_count >= FE_MAX_VARIANT_FIELDS) { err = ERR_STACK_OVERFLOW; break; }
                TypeDesc pty = fe_parse_type(
                    tokens, p, end,
                    struct_sym_hashes, struct_sym_ids, params.struct_sym_mask,
                    enum_sym_hashes, enum_sym_ids, params.enum_sym_mask,
                    consts, const_sym_hashes, const_sym_ids, params.const_sym_mask,
                    no_self, err
                );
                if (err != ERR_NONE) break;
                uint fi = v.field_count;
                v.field_tys[fi] = pty;
                v.field_offsets[fi] = voff;
                v.field_count = fi + 1u;
                voff += 8u;
                if (p < end && tokens[p].kind == TOK_COMMA) p++;
            }
            if (p < end && tokens[p].kind == TOK_RPAREN) p++;
            else if (err == ERR_NONE) err = ERR_SYNTAX;
        }
        if (p < end && tokens[p].kind == TOK_EQ && err == ERR_NONE) {
            p++; // consume `=`
            if (p < end && tokens[p].kind == TOK_MINUS) {
                p++;
                if (p < end && fe_is_int_tok(tokens[p].kind)) {
                    next_tag = uint(-int(tokens[p].data));
                    p++;
                } else {
                    err = ERR_SYNTAX;
                }
            } else if (p < end && fe_is_int_tok(tokens[p].kind)) {
                next_tag = tokens[p].data;
                p++;
            } else if (p < end && tokens[p].kind == TOK_IDENT) {
                uint cid = fe_sym_lookup(const_sym_hashes, const_sym_ids, params.const_sym_mask, tokens[p].data);
                if (cid != 0xFFFFFFFFu && consts[cid].ty_kind != FE_TY_TYPE_ALIAS) {
                    next_tag = consts[cid].val_lo;
                    p++;
                } else {
                    err = ERR_SYNTAX;
                }
            } else {
                err = ERR_SYNTAX;
            }
            v.tag = next_tag;
        }
        next_tag = v.tag + 1u;

        uint vidx = e.variant_start + vcount;
        variants[vidx] = v;
        if (voff > max_sz) max_sz = voff;

        uint mangled = fnv1a_combine(e.name_hash, vhash);
        fe_sym_insert(variant_sym_hashes, variant_sym_ids, params.variant_sym_mask, mangled, vidx);

        vcount++;
        if (p < end && tokens[p].kind == TOK_COMMA) p++;
    }

    e.variant_count = vcount;
    e.byte_size = max_sz;
    e.error_code = err;
    enums[eid] = e;
}

// Pass A2: Extract all `impl TypeName { ... }` and `impl TraitName for TypeName { ... }` headers in parallel.
kernel void fe_extract_impls(
    device const Token* tokens            [[buffer(0)]],
    device const uint*  brace_depth       [[buffer(1)]],
    device const uint*  impl_start_toks   [[buffer(2)]],
    device ImplHeader*  impls             [[buffer(3)]],
    device const uint*  struct_sym_hashes [[buffer(4)]],
    device const uint*  struct_sym_ids    [[buffer(5)]],
    device const uint*  enum_sym_hashes   [[buffer(6)]],
    device const uint*  enum_sym_ids      [[buffer(7)]],
    device const uint*  trait_sym_hashes  [[buffer(8)]],
    device const uint*  trait_sym_ids     [[buffer(9)]],
    constant FeParams&  params            [[buffer(10)]],
    uint iid [[thread_position_in_grid]]
) {
    if (iid >= params.num_impls) return;

    uint start = impl_start_toks[iid];
    uint limit = params.num_tokens;
    uint first_tok = (start + 1u < limit) ? (start + 1u) : start;
    uint name_tok = first_tok;
    uint trait_id = 0xFFFFFFFFu;
    uint trait_name_tok = first_tok;
    uint err = ERR_NONE;

    // Detect `impl TraitName for TargetType { ... }`
    if (first_tok + 2u < limit && tokens[first_tok].kind == TOK_IDENT &&
        tokens[first_tok + 1u].kind == TOK_KW_FOR) {
        uint trait_hash = tokens[first_tok].data;
        trait_name_tok = first_tok;
        uint tid = fe_sym_lookup(trait_sym_hashes, trait_sym_ids, params.trait_sym_mask, trait_hash);
        if (tid == 0xFFFFFFFFu) {
            err = ERR_UNKNOWN_TRAIT;
        } else {
            trait_id = tid;
        }
        name_tok = first_tok + 2u;
    }

    uint target_hash = (name_tok < limit && tokens[name_tok].kind == TOK_IDENT) ? tokens[name_tok].data : 0u;
    uint target_kind = FE_TY_UNKNOWN;
    uint target_id = 0xFFFFFFFFu;

    if (err == ERR_NONE) {
        uint sid = fe_sym_lookup(struct_sym_hashes, struct_sym_ids, params.struct_sym_mask, target_hash);
        if (sid != 0xFFFFFFFFu) {
            target_kind = FE_TY_STRUCT;
            target_id = sid;
        } else {
            uint eid = fe_sym_lookup(enum_sym_hashes, enum_sym_ids, params.enum_sym_mask, target_hash);
            if (eid != 0xFFFFFFFFu) {
                target_kind = FE_TY_ENUM;
                target_id = eid;
            } else if (target_hash == FE_HASH_I64 || target_hash == FE_HASH_ISIZE) {
                target_kind = FE_TY_I64; target_id = 0u;
            } else if (target_hash == FE_HASH_U64 || target_hash == FE_HASH_USIZE) {
                target_kind = FE_TY_U64; target_id = 0u;
            } else if (target_hash == FE_HASH_I32) {
                target_kind = FE_TY_I32; target_id = 0u;
            } else if (target_hash == FE_HASH_U32 || target_hash == FE_HASH_CHAR) {
                target_kind = FE_TY_U32; target_id = 0u;
            } else if (target_hash == FE_HASH_U8) {
                target_kind = FE_TY_U8; target_id = 0u;
            } else if (target_hash == FE_HASH_F64 || target_hash == FE_HASH_F32) {
                target_kind = FE_TY_F64; target_id = 0u;
            } else if (target_hash == FE_HASH_BOOL) {
                target_kind = FE_TY_BOOL; target_id = 0u;
            } else {
                err = ERR_UNKNOWN_TYPE;
            }
        }
    }

    uint p = name_tok + 1u;
    uint body_tok = limit;
    while (p < limit) {
        if (tokens[p].kind == TOK_LBRACE && brace_depth[p] == 0u) {
            body_tok = p;
            break;
        }
        p++;
    }

    uint end_tok = limit;
    if (body_tok < limit) {
        for (uint q = body_tok + 1u; q < limit; q++) {
            if (tokens[q].kind == TOK_RBRACE && brace_depth[q] == 1u) {
                end_tok = q + 1u;
                break;
            }
        }
    }

    ImplHeader ih;
    ih.start_tok = start;
    ih.end_tok = end_tok;
    ih.body_tok = body_tok;
    ih.target_name_tok = name_tok;
    ih.target_hash = target_hash;
    ih.target_kind = target_kind;
    ih.target_id = target_id;
    ih.error_code = err;
    ih.trait_id = trait_id;
    ih.trait_name_tok = trait_name_tok;
    ih.pad0 = 0u;
    ih.pad1 = 0u;
    impls[iid] = ih;
}

// Pass A3: Resolve exact inline byte sizes & offsets for nested structs, enums, and arrays.
// Dispatched across `max(num_structs, num_enums)` threads; run 4 iterations in one command batch.
kernel void fe_finalize_layouts(
    device StructDef*  structs [[buffer(0)]],
    device FieldDef*   fields  [[buffer(1)]],
    device EnumDef*    enums   [[buffer(2)]],
    device VariantDef* variants[[buffer(3)]],
    constant FeParams& params  [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < params.num_structs) {
        StructDef s = structs[gid];
        uint off = 0u;
        for (uint fi = 0u; fi < s.field_count; fi++) {
            uint idx = s.field_start + fi;
            FieldDef fd = fields[idx];
            fd.byte_offset = off;
            fields[idx] = fd;
            off += fe_type_byte_size(fd.ty, structs, enums);
        }
        s.byte_size = (off >= 8u) ? off : 8u;
        structs[gid] = s;
    }

    if (gid < params.num_enums) {
        EnumDef e = enums[gid];
        uint max_sz = 8u;
        for (uint vi = 0u; vi < e.variant_count; vi++) {
            uint vidx = e.variant_start + vi;
            VariantDef v = variants[vidx];
            uint off = 8u;
            for (uint k = 0u; k < v.field_count; k++) {
                v.field_offsets[k] = off;
                off += fe_type_byte_size(v.field_tys[k], structs, enums);
            }
            variants[vidx] = v;
            if (off > max_sz) max_sz = off;
        }
        e.byte_size = max_sz;
        enums[gid] = e;
    }
}

// Pass A4: Extract all free functions AND `impl` methods (incl. default trait methods) in parallel,
// compute sret & scratch caps, record parameter types, and insert into lock-free `fn_sym`.
kernel void fe_extract_fns(
    device const Token*      tokens            [[buffer(0)]],
    device const uint*       brace_depth       [[buffer(1)]],
    device const uint*       fn_start_toks     [[buffer(2)]],
    device const ImplHeader* impls             [[buffer(3)]],
    device const StructDef*  structs           [[buffer(4)]],
    device const EnumDef*    enums             [[buffer(5)]],
    device const uint*       struct_sym_hashes [[buffer(6)]],
    device const uint*       struct_sym_ids    [[buffer(7)]],
    device const uint*       enum_sym_hashes   [[buffer(8)]],
    device const uint*       enum_sym_ids      [[buffer(9)]],
    device const ConstDef*   consts            [[buffer(10)]],
    device const uint*       const_sym_hashes  [[buffer(11)]],
    device const uint*       const_sym_ids     [[buffer(12)]],
    device FeFnHeader*       fn_headers        [[buffer(13)]],
    device TypeDesc*         fn_param_tys      [[buffer(14)]],
    device MethodInfo*       methods           [[buffer(15)]],
    device uint*             scratch_caps      [[buffer(16)]],
    device atomic_uint*      fn_sym_hashes     [[buffer(17)]],
    device uint*             fn_sym_ids        [[buffer(18)]],
    device const uint*       fn_forced_impl_ids[[buffer(19)]],
    constant FeParams&       params            [[buffer(20)]],
    uint fid [[thread_position_in_grid]]
) {
    if (fid >= params.num_fns) return;

    uint start = fn_start_toks[fid];
    uint limit = params.num_tokens;
    uint fn_depth = brace_depth[start];

    // Determine if this `fn` sits inside an `impl` block (or is a synthesized default trait method).
    uint impl_id = 0xFFFFFFFFu;
    TypeDesc self_ty = fe_ty_unknown();
    uint target_hash = 0u;
    uint flags = 0u;

    uint forced_iid = (params.num_traits > 0u) ? fn_forced_impl_ids[fid] : 0xFFFFFFFFu;
    if (forced_iid != 0xFFFFFFFFu && forced_iid < params.num_impls) {
        ImplHeader ih = impls[forced_iid];
        impl_id = forced_iid;
        flags |= FE_FN_FLAG_IS_METHOD;
        target_hash = ih.target_hash;
        if (ih.target_kind != FE_TY_UNKNOWN) {
            uint sfl = (ih.target_hash == FE_HASH_CHAR) ? FE_TY_FLAG_CHAR : 0u;
            self_ty = fe_ty_make(ih.target_kind, (ih.target_kind == FE_TY_STRUCT || ih.target_kind == FE_TY_ENUM) ? ih.target_id : 0u, 0u, sfl);
        }
    } else if (fn_depth == 1u && params.num_impls > 0u) {
        // Upper-bound binary search for last impl with `start_tok < start`.
        uint lo = 0u;
        uint hi = params.num_impls;
        while (lo < hi) {
            uint mid = (lo + hi) >> 1;
            if (impls[mid].start_tok < start) lo = mid + 1u;
            else hi = mid;
        }
        if (lo > 0u) {
            uint cand = lo - 1u;
            ImplHeader ih = impls[cand];
            if (start > ih.body_tok && start < ih.end_tok) {
                impl_id = cand;
                flags |= FE_FN_FLAG_IS_METHOD;
                target_hash = ih.target_hash;
                if (ih.target_kind != FE_TY_UNKNOWN) {
                    uint sfl = (ih.target_hash == FE_HASH_CHAR) ? FE_TY_FLAG_CHAR : 0u;
                    self_ty = fe_ty_make(ih.target_kind, (ih.target_kind == FE_TY_STRUCT || ih.target_kind == FE_TY_ENUM) ? ih.target_id : 0u, 0u, sfl);
                }
            }
        }
    }

    uint name_tok = (start + 1u < limit) ? (start + 1u) : start;
    uint raw_hash = (tokens[name_tok].kind == TOK_IDENT) ? tokens[name_tok].data : 0u;
    uint mangled_hash = (impl_id != 0xFFFFFFFFu && target_hash != 0u && raw_hash != 0u)
        ? fnv1a_combine(target_hash, raw_hash)
        : raw_hash;

    // Parse parameter list `(...)`
    uint p = name_tok + 1u;
    uint param_count = 0u;
    uint self_is_ref = 0u;
    uint self_is_mut = 0u;
    uint sig_err = ERR_NONE;

    uint pbase = fid * FE_MAX_FN_PARAMS;
    for (uint k = 0u; k < FE_MAX_FN_PARAMS; k++) {
        fn_param_tys[pbase + k] = fe_ty_unknown();
    }

    if (p < limit && tokens[p].kind == TOK_LPAREN) {
        p++; // consume `(`
        while (p < limit && tokens[p].kind != TOK_RPAREN) {
            uint param_start = p;
            if (param_count >= FE_MAX_FN_PARAMS) { sig_err = ERR_STACK_OVERFLOW; break; }

            // Check receiver forms: `self`, `mut self`, `&self`, `&mut self`
            if (tokens[p].kind == TOK_AMP && (p + 1u < limit)) {
                uint q = p + 1u;
                bool rmut = false;
                if (tokens[q].kind == TOK_APOSTROPHE) {
                    q++;
                    if (q < limit && tokens[q].kind == TOK_IDENT) q++;
                }
                if (q < limit && tokens[q].kind == TOK_KW_MUT) {
                    rmut = true;
                    q++;
                }
                if (q < limit && fe_is_self_val(tokens[q])) {
                    flags |= FE_FN_FLAG_HAS_SELF;
                    self_is_ref = 1u;
                    self_is_mut = rmut ? 1u : 0u;
                    fn_param_tys[pbase + param_count] = fe_ty_make_ref(self_ty, rmut);
                    param_count++;
                    p = q + 1u;
                    if (p < limit && tokens[p].kind == TOK_COMMA) p++;
                    continue;
                }
            }
            if (fe_is_self_val(tokens[p]) ||
                (tokens[p].kind == TOK_KW_MUT && p + 1u < limit && fe_is_self_val(tokens[p + 1u]))) {
                if (tokens[p].kind == TOK_KW_MUT) {
                    self_is_mut = 1u;
                    p++;
                }
                flags |= FE_FN_FLAG_HAS_SELF;
                fn_param_tys[pbase + param_count] = self_ty;
                param_count++;
                p++;
                if (p < limit && tokens[p].kind == TOK_COMMA) p++;
                continue;
            }

            // Standard parameter: `[mut] ident : Type`
            if (tokens[p].kind == TOK_KW_MUT) p++;
            if (p < limit && (tokens[p].kind == TOK_IDENT || fe_is_underscore(tokens[p]))) {
                p++;
            }
            if (p < limit && tokens[p].kind == TOK_COLON) {
                p++;
                uint perr = ERR_NONE;
                TypeDesc pty = fe_parse_type(
                    tokens, p, limit,
                    struct_sym_hashes, struct_sym_ids, params.struct_sym_mask,
                    enum_sym_hashes, enum_sym_ids, params.enum_sym_mask,
                    consts, const_sym_hashes, const_sym_ids, params.const_sym_mask,
                    self_ty, perr
                );
                if (perr != ERR_NONE && sig_err == ERR_NONE) sig_err = perr;
                fn_param_tys[pbase + param_count] = pty;
                param_count++;
            }
            // Skip any remaining tokens in this param up to depth-0 `,` or `)`
            uint pdepth = 0u;
            while (p < limit) {
                uint pk = tokens[p].kind;
                if (pk == TOK_LPAREN || pk == TOK_LBRACKET) pdepth++;
                else if (pk == TOK_RPAREN) {
                    if (pdepth == 0u) break;
                    pdepth--;
                } else if (pk == TOK_RBRACKET) {
                    if (pdepth > 0u) pdepth--;
                } else if (pk == TOK_COMMA && pdepth == 0u) {
                    break;
                }
                p++;
            }
            if (p < limit && tokens[p].kind == TOK_COMMA) p++;
            if (p == param_start) {
                if (sig_err == ERR_NONE) sig_err = ERR_SYNTAX;
                break;
            }
        }
        if (p < limit && tokens[p].kind == TOK_RPAREN) p++;
    }

    // Parse optional return type `-> Type`
    TypeDesc ret_ty = fe_ty_unit();
    if (p < limit && tokens[p].kind == TOK_ARROW) {
        p++;
        uint rerr = ERR_NONE;
        ret_ty = fe_parse_type(
            tokens, p, limit,
            struct_sym_hashes, struct_sym_ids, params.struct_sym_mask,
            enum_sym_hashes, enum_sym_ids, params.enum_sym_mask,
            consts, const_sym_hashes, const_sym_ids, params.const_sym_mask,
            self_ty, rerr
        );
        if (rerr != ERR_NONE && sig_err == ERR_NONE) sig_err = rerr;
    }

    uint ret_byte_size = 0u;
    if (fe_ty_is_aggregate(ret_ty)) {
        flags |= FE_FN_FLAG_HAS_SRET;
        ret_byte_size = fe_type_byte_size(ret_ty, structs, enums);
    }

    // Find opening `{` at `brace_depth == fn_depth`
    uint body_tok = limit;
    while (p < limit) {
        if (tokens[p].kind == TOK_LBRACE && brace_depth[p] == fn_depth) {
            body_tok = p;
            break;
        }
        p++;
    }

    // Find matching closing `}` at `brace_depth == fn_depth + 1`
    uint end_tok = limit;
    if (body_tok < limit) {
        for (uint q = body_tok + 1u; q < limit; q++) {
            if (tokens[q].kind == TOK_RBRACE && brace_depth[q] == fn_depth + 1u) {
                end_tok = q + 1u;
                break;
            }
        }
    }

    uint tok_len = (end_tok > start) ? (end_tok - start) : 0u;
    uint cap = tok_len * 14u + 256u;

    FeFnHeader h;
    h.start_tok = start;
    h.end_tok = end_tok;
    h.body_tok = body_tok;
    h.name_tok = name_tok;
    h.name_hash = mangled_hash;
    h.raw_name_hash = raw_hash;
    h.param_count = param_count;
    h.flags = flags | ((sig_err & 0xFFu) << 24);
    h.impl_id = impl_id;
    h.scratch_offset = 0u;
    h.scratch_cap = cap;
    h.ret_byte_size = ret_byte_size;
    h.ret_ty = ret_ty;
    fn_headers[fid] = h;
    scratch_caps[fid] = cap;

    MethodInfo mi;
    mi.fn_id = fid;
    mi.impl_id = impl_id;
    mi.target_hash = target_hash;
    mi.method_hash = raw_hash;
    mi.mangled_hash = mangled_hash;
    mi.has_self = ((flags & FE_FN_FLAG_HAS_SELF) != 0u) ? 1u : 0u;
    mi.self_is_ref = self_is_ref;
    mi.self_is_mut = self_is_mut;
    methods[fid] = mi;

    fe_sym_insert(fn_sym_hashes, fn_sym_ids, params.fn_sym_mask, mangled_hash, fid);
}

// ============================================================================
// Stage B: Parallel Function Compilation + Union-Find Type Inference & Lowering
// ============================================================================

constant uint FE_MAX_LOCALS         = 96;
constant uint FE_MAX_TY_VARS        = 240;
constant uint FE_MAX_OP_STACK       = 32;
constant uint FE_MAX_VAL_STACK      = 32;
constant uint FE_MAX_CTRL_STACK     = 24;
constant uint FE_MAX_PATCHES        = 64;
constant uint FE_ADDR_TAKEN_WORDS   = 16; // 512-bit O(1) bloom bitset (unlimited address-taken locals!)
constant uint FE_MAX_REGS           = 254;
constant uint FE_MAX_CLOSURES       = 8;
constant uint FE_MAX_CLOSURE_PARAMS = 4;
constant uint FE_MAX_CL_CALL_DEPTH  = 4;

// Operator / Expression-frame kinds (uint, never uchar switch!)
constant uint FE_OPK_LPAREN       = 1;
constant uint FE_OPK_CALL         = 2;
constant uint FE_OPK_VARIANT      = 3;
constant uint FE_OPK_STRUCT_LIT   = 4;
constant uint FE_OPK_ARRAY_LIT    = 5;
constant uint FE_OPK_INDEX        = 6;
constant uint FE_OPK_UNARY        = 7;
constant uint FE_OPK_DEREF        = 8;
constant uint FE_OPK_REF          = 9;
constant uint FE_OPK_BIN          = 10;
constant uint FE_OPK_AND          = 11;
constant uint FE_OPK_OR           = 12;
constant uint FE_OPK_BUILTIN      = 13;
constant uint FE_OPK_TUPLE        = 14;
constant uint FE_OPK_SLICE_RANGE  = 15;
constant uint FE_OPK_CLOSURE_CALL = 16;
constant uint FE_OPK_CLOSURE_BODY = 17;
constant uint FE_OPK_IF_COND      = 18;
constant uint FE_OPK_IF_THEN      = 19;
constant uint FE_OPK_IF_ELSE      = 20;
constant uint FE_OPK_TUPLE_STRUCT = 21;
constant uint FE_OPK_BLOCK        = 22;
constant uint FE_OPK_LET_INIT     = 23;

// Control-flow frame kinds
constant uint FE_CTRL_FN             = 0;
constant uint FE_CTRL_BLOCK          = 1;
constant uint FE_CTRL_IF             = 2;
constant uint FE_CTRL_ELSE           = 3;
constant uint FE_CTRL_WHILE          = 4;
constant uint FE_CTRL_LOOP           = 5;
constant uint FE_CTRL_FOR            = 6;
constant uint FE_CTRL_MATCH          = 7;
constant uint FE_CTRL_MATCH_ARM      = 8;
constant uint FE_CTRL_CLOSURE_INLINE = 9;

