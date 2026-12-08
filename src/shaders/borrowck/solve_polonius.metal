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
