//! Bitset Datalog Polonius fixed-point solver (`cpu_solve_polonius`, 1:1 mirror of `solve_polonius.metal`).

use super::*;
use crate::bytecode::*;

pub(super) fn cpu_solve_polonius(facts: &BckFnFacts) -> BckFnResult {
    let mut res = BckFnResult {
        error_code: ERR_NONE,
        error_tok: 0,
        num_points: facts.num_points,
        num_vars: facts.num_vars,
        num_loans: facts.num_loans,
        num_edges: facts.num_edges,
        liveness_iters: 0,
        solver_iters: 0,
    };

    if (facts.fn_flags & BCK_FN_SKIPPED) != 0 || facts.num_points == 0 {
        return res;
    }
    if facts.early_err_code != ERR_NONE {
        res.error_code = facts.early_err_code;
        res.error_tok = facts.early_err_tok;
        return res;
    }

    let p_cnt = (facts.num_points as usize).min(BCK_MAX_POINTS);
    let v_cnt = (facts.num_vars as usize).min(BCK_MAX_VARS);
    let l_cnt = (facts.num_loans as usize).min(BCK_MAX_LOANS);
    let e_cnt = (facts.num_edges as usize).min(BCK_MAX_EDGES);
    let s_cnt = (facts.num_subsets as usize).min(BCK_MAX_SUBSETS);

    let mut var_all_loans = [0u32; BCK_MAX_VARS];
    let mut var_mut_loans = [0u32; BCK_MAX_VARS];
    let mut origin_loans = [0u32; BCK_MAX_VARS];
    origin_loans[..v_cnt].copy_from_slice(&facts.var_init_loans[..v_cnt]);

    for l in 0..l_cnt {
        let lv = facts.loan_var[l] as usize;
        if lv < v_cnt {
            let lbit = 1u32 << l;
            var_all_loans[lv] |= lbit;
            if (facts.loan_mut_mask & lbit) != 0 {
                var_mut_loans[lv] |= lbit;
            }
        }
    }

    if s_cnt > 0 && l_cnt > 0 {
        for _ in 0..=BCK_MAX_SUBSETS {
            let mut changed = false;
            for s in 0..s_cnt {
                let packed = facts.subsets[s];
                let from_v = ((packed >> 8) & 0xFF) as usize;
                let to_v = (packed & 0xFF) as usize;
                if from_v < v_cnt && to_v < v_cnt {
                    let next_o = origin_loans[to_v] | origin_loans[from_v];
                    if next_o != origin_loans[to_v] {
                        origin_loans[to_v] = next_o;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    let mut vars_with_origins = 0u64;
    for (v, &ol) in origin_loans.iter().enumerate().take(v_cnt) {
        if ol != 0 {
            vars_with_origins |= 1u64 << v;
        }
    }

    let mut state_in = [0u64; BCK_MAX_POINTS];
    let mut state_out = [0u64; BCK_MAX_POINTS];
    let mut active_origin_loans = [0u32; BCK_MAX_POINTS];
    let mut loan_live_in = [0u32; BCK_MAX_POINTS];
    let mut loan_live_out = [0u32; BCK_MAX_POINTS];

    // Backward liveness fixed point (Polonius NLL)
    let mut live_iters = 0u32;
    if vars_with_origins != 0 {
        state_in[..p_cnt].copy_from_slice(&facts.pt_use[..p_cnt]);
        for _ in 0..(BCK_MAX_POINTS + 2) {
            live_iters += 1;
            let mut changed = false;
            for e in 0..e_cnt {
                let packed = facts.edges[e];
                let from_p = ((packed >> 8) & 0xFF) as usize;
                let to_p = (packed & 0xFF) as usize;
                if from_p < p_cnt && to_p < p_cnt {
                    let next_out = state_out[from_p] | state_in[to_p];
                    if next_out != state_out[from_p] {
                        state_out[from_p] = next_out;
                        let next_in = facts.pt_use[from_p] | (next_out & !facts.pt_def[from_p]);
                        state_in[from_p] = next_in;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        for p in 0..p_cnt {
            let live_refs = state_in[p] & vars_with_origins;
            let mut act = 0u32;
            if live_refs != 0 {
                for (v, &ol) in origin_loans.iter().enumerate().take(v_cnt) {
                    if (live_refs & (1u64 << v)) != 0 {
                        act |= ol;
                    }
                }
            }
            active_origin_loans[p] = act;
        }
    }
    res.liveness_iters = live_iters;

    // Forward Polonius loan propagation fixed point
    let mut solve_iters = 0u32;
    loan_live_out[..p_cnt].copy_from_slice(&facts.pt_loan_issued[..p_cnt]);
    if l_cnt > 0 && vars_with_origins != 0 {
        for _ in 0..(BCK_MAX_POINTS + 2) {
            solve_iters += 1;
            let mut changed = false;
            for e in 0..e_cnt {
                let packed = facts.edges[e];
                let from_p = ((packed >> 8) & 0xFF) as usize;
                let to_p = (packed & 0xFF) as usize;
                if from_p < p_cnt && to_p < p_cnt {
                    let flowed = loan_live_out[from_p] & active_origin_loans[to_p];
                    let next_in = loan_live_in[to_p] | flowed;
                    if next_in != loan_live_in[to_p] {
                        loan_live_in[to_p] = next_in;
                        loan_live_out[to_p] = next_in | facts.pt_loan_issued[to_p];
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    // Forward move-state fixed point
    let move_mask = facts.var_is_move_mask;
    for p in 0..p_cnt {
        state_in[p] = 0;
        state_out[p] = facts.pt_moved[p] & move_mask;
    }
    if move_mask != 0 {
        for _ in 0..(BCK_MAX_POINTS + 2) {
            solve_iters += 1;
            let mut changed = false;
            for e in 0..e_cnt {
                let packed = facts.edges[e];
                let from_p = ((packed >> 8) & 0xFF) as usize;
                let to_p = (packed & 0xFF) as usize;
                if from_p < p_cnt && to_p < p_cnt {
                    let next_in = state_in[to_p] | state_out[from_p];
                    if next_in != state_in[to_p] {
                        state_in[to_p] = next_in;
                        state_out[to_p] = ((next_in & !facts.pt_reinit[to_p]) | facts.pt_moved[to_p]) & move_mask;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }
    res.solver_iters = solve_iters;

    // Error rule evaluation
    for p in 0..p_cnt {
        let rinfo = facts.pt_ret_info[p];
        let ptok = facts.pt_tok[p];

        if (rinfo & BCK_RET_IMMEDIATE_UAM) != 0 {
            res.error_code = ERR_USE_AFTER_MOVE;
            res.error_tok = ptok;
            break;
        }
        if (rinfo & BCK_RET_IMMEDIATE_CONFLICT) != 0 {
            res.error_code = ERR_BORROW_CONFLICT;
            res.error_tok = ptok;
            break;
        }
        if (rinfo & (BCK_RET_DIRECT_LOCAL_REF | BCK_RET_IMMEDIATE_DANGLING)) != 0 {
            res.error_code = ERR_DANGLING_REF;
            res.error_tok = ptok;
            break;
        }

        let moved_in_p = state_in[p];
        if moved_in_p != 0 {
            let used_or_borr = facts.pt_use[p] | facts.pt_moved[p] | facts.pt_borrow_imm[p] | facts.pt_borrow_mut[p];
            if (used_or_borr & moved_in_p) != 0 {
                res.error_code = ERR_USE_AFTER_MOVE;
                res.error_tok = ptok;
                break;
            }
        }

        let active_loans = loan_live_in[p];
        if active_loans != 0 {
            let mut_access = facts.pt_mutated[p] | facts.pt_borrow_mut[p] | facts.pt_moved[p];
            let imm_access = facts.pt_borrow_imm[p] | facts.pt_use[p];
            let touched = mut_access | imm_access;
            let mut found_conflict = false;
            if touched != 0 {
                for v in 0..v_cnt {
                    let vbit = 1u64 << v;
                    if (touched & vbit) == 0 {
                        continue;
                    }
                    let loans_v = active_loans & var_all_loans[v];
                    if loans_v == 0 {
                        continue;
                    }
                    if (mut_access & vbit) != 0 {
                        found_conflict = true;
                        break;
                    }
                    let mut_loans_v = active_loans & var_mut_loans[v];
                    if mut_loans_v != 0 && (imm_access & vbit) != 0 {
                        found_conflict = true;
                        break;
                    }
                }
            }
            if found_conflict {
                res.error_code = ERR_BORROW_CONFLICT;
                res.error_tok = ptok;
                break;
            }
        }

        let rv = (rinfo & BCK_RET_VAR_MASK) as usize;
        if rv < v_cnt {
            let live_here = loan_live_in[p] | facts.pt_loan_issued[p];
            let escaping = origin_loans[rv] & live_here & facts.loan_local_mask;
            if escaping != 0 {
                res.error_code = ERR_DANGLING_REF;
                res.error_tok = ptok;
                break;
            }
        }
    }

    res
}
