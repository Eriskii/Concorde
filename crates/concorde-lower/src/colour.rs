//! Stack colouring (`LOWER.md`, "Stack colouring"): a function whose frame objects pass `COLOUR_MIN` bytes is lowered
//! again with its objects of more than 16 bytes tracked as a coroutine body's are (`Base::Obj`, `coro_live.rs`'s events:
//! reads, whole and partial writes, borrows, storage ends), and the objects whose address never escapes (no borrow)
//! share frame room when they are never live at the same time; a borrowed object keeps room of its own. Liveness is of
//! the bytes an object holds: from a write to the last read after it, over the function's control flow.
//!
//! What makes an object's events its accesses: every address of a tracked object comes from `Fx::obj_addr`, with the
//! kind of access it is for; one used later than where it is computed is a borrow (`addr`, `addr_deferred`), but for
//! the copies a call's arguments are, which the call itself reads again (`emit_call`).

use crate::R;
use crate::coro_live::{EV_ALLOC, EV_BORROW, EV_DEF, EV_PART, EV_USE, Flow, bit, clr, set, union};
use crate::fx::{CoroFx, Fx, Pl};
use concorde_codegen::ir::{Op, Slot, op_bound};
use concorde_codegen::opcodes::*;
use concorde_ty::solve_cpu::tcx::FxMap;

/// `CoroFx::flavor` of a function lowered for colouring (no coroutine).
pub const COLOUR: u32 = u32::MAX;

/// The far area (bytes of frame objects of more than 16 bytes) from which a function is lowered again for colouring.
pub const COLOUR_MIN: u32 = 32 << 10;

/// Visits of a block before the liveness gives up (the lattice is finite; this only bounds a bug).
const MAX_VISITS: usize = 2048;

impl CoroFx {
    /// The object tracking of a function lowered for colouring: no upvars, no tag, no suspension point.
    pub fn colour() -> CoroFx {
        CoroFx {
            flavor: COLOUR,
            env: 0,
            too_aligned: false,
            immovable: true,
            objs: vec![],
            n_up: 0,
            addr_ops: vec![],
            events: vec![],
            tag_ops: vec![],
            saves: vec![],
            restores: vec![],
            drop_paths: vec![],
            zero: 0,
            scoped: vec![],
            flag_slots: vec![],
            param_caps: 0,
            cap_local: FxMap::default(),
            stmt_objs: vec![],
            keeps: vec![],
            super_let: false,
            sync_drops: false,
            arg: Pl { b: crate::fx::Base::Fr(0), off: 0, meta: None },
            arg_ty: 0,
            mode: 0,
            resumes: vec![],
            suspend_live: vec![],
            scratch: [0; 3],
            state_ty: 0,
            yield_ty: 0,
            value_ty: 0,
            dispatch: concorde_codegen::ir::Block(0),
            start: concorde_codegen::ir::Block(0),
            start_ents: vec![],
            node: u32::MAX,
            cty: 0,
        }
    }
}

impl Fx<'_, '_, '_> {
    /// Whether this is a coroutine body (not a function lowered for colouring).
    pub fn in_coro(&self) -> bool {
        self.coro.as_ref().is_some_and(|c| c.flavor != COLOUR)
    }

    /// Whether this function is lowered for colouring.
    pub fn colouring(&self) -> bool {
        self.coro.as_ref().is_some_and(|c| c.flavor == COLOUR)
    }

    /// The address of `p` for an access of kind `kind` that comes later than where it is computed (a C call's
    /// by-pointer aggregate, an LLVM intrinsic's operands): a borrow when colouring (its room is its own), else as given.
    pub fn addr_deferred(&mut self, p: Pl, kind: u8) -> Slot {
        let kind = if self.colouring() { EV_BORROW } else { kind };
        self.addr_as(p, kind)
    }

    /// The body is lowered for colouring: the objects whose address never escapes get room by their liveness (two that
    /// are live at the same time never overlap), the others room of their own; every object address becomes a
    /// `FrameAddr` of it.
    pub fn colour_finish(&mut self) -> R<()> {
        let (flow, entry) = self.body_flow();
        let c = self.coro.as_ref().unwrap();
        let n = c.objs.len();
        let mut borrowed = vec![false; n];
        for &(_, k, o) in &c.events {
            if k == EV_BORROW {
                borrowed[o as usize] = true;
            }
        }
        let mut unb_idx = vec![u32::MAX; n];
        let mut n_unb = 0usize;
        for o in 0..n {
            if !borrowed[o] {
                unb_idx[o] = n_unb as u32;
                n_unb += 1;
            }
        }
        let (conflicts, cw) = colour_conflicts(&flow, entry, &c.events, n_unb, &unb_idx)?;
        // Room: borrowed objects first, each its own; then the others, largest first, each at the lowest offset that
        // overlaps no object it conflicts with that already has room.
        let mut at = vec![u32::MAX; n];
        let mut area = 0u32;
        for o in 0..n {
            if borrowed[o] {
                let ob = &c.objs[o];
                area = area.next_multiple_of(ob.align.max(1));
                at[o] = area;
                area += ob.size;
            }
        }
        let shared_base = area.next_multiple_of(16);
        let mut order: Vec<usize> = (0..n).filter(|&o| !borrowed[o]).collect();
        order.sort_by_key(|&o| (std::cmp::Reverse(c.objs[o].size), o));
        let mut placed: Vec<usize> = vec![];
        let mut busy: Vec<(u32, u32)> = vec![];
        for &o in &order {
            let (size, align) = (c.objs[o].size, c.objs[o].align.max(1));
            let ou = unb_idx[o] as usize;
            let row = &conflicts[ou * cw..(ou + 1) * cw];
            busy.clear();
            busy.extend(placed.iter().filter(|&&p| bit(row, unb_idx[p] as usize)).map(|&p| {
                let lo = at[p] - shared_base;
                (lo, lo + c.objs[p].size)
            }));
            busy.sort_unstable();
            let mut off = 0u32;
            for &(lo, hi) in &busy {
                if off + size <= lo {
                    break;
                }
                if hi > off {
                    off = hi.next_multiple_of(align);
                }
            }
            at[o] = shared_base + off;
            area = area.max(shared_base + off + size);
            placed.push(o);
        }
        let base = if area > 0 { self.b.slot_bytes(area.max(32), 16) } else { 0 };
        let addr_ops = c.addr_ops.clone();
        let ops = self.b.m.ops.as_mut_slice();
        let mut bound = self.b.m.bound_words as i64;
        for &(i, o, off) in &addr_ops {
            let new =
                Op { code: OP_FRAMEADDR, ty: TY_PTR, flags: 0, d: ops[i].d, a: base + at[o as usize] + off, b: 0 };
            bound += op_bound(&new) as i64 - op_bound(&ops[i]) as i64;
            ops[i] = new;
        }
        self.b.m.bound_words = bound as u64;
        Ok(())
    }
}

/// Symmetric flat bitmatrix (`n_unb * w` words) of unborrowed objects (`0..n_unb`, compacted via `unb_idx`) live at
/// the same time. An object is live from a write of it to the last read after it; conflicts are recorded where one is
/// written (against every object live after the write) and at the entry.
#[allow(clippy::needless_range_loop)]
fn colour_conflicts(
    flow: &Flow,
    entry: usize,
    events: &[(u32, u8, u32)],
    n_unb: usize,
    unb_idx: &[u32],
) -> R<(Vec<u64>, usize)> {
    if n_unb == 0 {
        return Ok((Vec::new(), 1));
    }
    let ops = &flow.ops;
    let nb = flow.blocks.len();
    let w = n_unb.div_ceil(64).max(1);
    let n_ev_slots = ops.len() + 1;
    // Flat CSR of unborrowed object events (`ev_off`, `ev_data`), preserving exact original event order per op.
    let mut ev_off = vec![0u32; n_ev_slots + 1];
    for &(at, kind, o) in events {
        let i = at as usize;
        if matches!(kind, EV_USE | EV_DEF | EV_PART | EV_ALLOC)
            && i >= flow.base
            && i - flow.base <= ops.len()
            && unb_idx[o as usize] != u32::MAX
        {
            ev_off[i - flow.base + 1] += 1;
        }
    }
    for i in 0..n_ev_slots {
        ev_off[i + 1] += ev_off[i];
    }
    let total_evs = ev_off[n_ev_slots] as usize;
    let mut ev_data = vec![(0u8, 0u32); total_evs];
    let mut ev_cur = ev_off[..n_ev_slots].to_vec();
    for &(at, kind, o) in events {
        let i = at as usize;
        if matches!(kind, EV_USE | EV_DEF | EV_PART | EV_ALLOC)
            && i >= flow.base
            && i - flow.base <= ops.len()
        {
            let u = unb_idx[o as usize];
            if u != u32::MAX {
                let rel = i - flow.base;
                let idx = ev_cur[rel] as usize;
                ev_data[idx] = (kind, u);
                ev_cur[rel] += 1;
            }
        }
    }
    let evs_of = |i: usize| -> &[(u8, u32)] { &ev_data[ev_off[i] as usize..ev_off[i + 1] as usize] };

    // Per block: the edges out (op, target) and the ops that run (to the first terminator).
    let (mut edges, mut stop, mut tg) = (vec![vec![]; nb], vec![0usize; nb], vec![]);
    for b in 0..nb {
        let (s, e) = flow.blocks[b];
        stop[b] = e;
        for i in s..e {
            let (to, term) = Flow::exit(&ops[i]);
            if let Some(id) = to {
                flow.targets(id, &mut tg);
                edges[b].extend(tg.iter().map(|&t| (i, t)));
            }
            if term {
                stop[b] = i + 1;
                break;
            }
        }
    }
    let rpo = crate::coro_live::compute_rpo(nb, entry, &edges);
    let mut single_exit = vec![false; nb];
    let mut bb_gen = vec![0u64; nb * w];
    let mut bb_kill = vec![0u64; nb * w];
    for &b in &rpo {
        let (s, stp) = (flow.blocks[b].0, stop[b]);
        if edges[b].is_empty() || edges[b].iter().all(|&(i, _)| i + 1 == stp) {
            single_exit[b] = true;
            let (g, k) = (&mut bb_gen[b * w..(b + 1) * w], &mut bb_kill[b * w..(b + 1) * w]);
            for i in (s..stp).rev() {
                for &(ek, u) in evs_of(i).iter().rev() {
                    match ek {
                        EV_USE => set(g, u as usize),
                        EV_DEF | EV_ALLOC => {
                            clr(g, u as usize);
                            set(k, u as usize);
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    // Backward liveness of the objects' bytes via reverse-RPO iterative sweep (flat `nb * w` bitset).
    let preds = crate::coro_live::build_preds(nb, &edges);
    let mut live_in = vec![0u64; nb * w];
    let mut dirty = vec![false; nb];
    for &b in &rpo {
        dirty[b] = true;
    }
    let mut visits = vec![0usize; nb];
    let mut live_buf = vec![0u64; w];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in rpo.iter().rev() {
            if !dirty[b] {
                continue;
            }
            dirty[b] = false;
            visits[b] += 1;
            if visits[b] > MAX_VISITS {
                return Err("colouring: liveness does not settle".into());
            }
            live_buf.fill(0);
            if single_exit[b] {
                for &(_, t) in &edges[b] {
                    union(&mut live_buf, &live_in[t * w..(t + 1) * w]);
                }
                let (g, k) = (&bb_gen[b * w..(b + 1) * w], &bb_kill[b * w..(b + 1) * w]);
                for j in 0..w {
                    live_buf[j] = g[j] | (live_buf[j] & !k[j]);
                }
            } else {
                let (s, _) = flow.blocks[b];
                let mut ei = edges[b].len();
                for i in (s..stop[b]).rev() {
                    while ei > 0 && edges[b][ei - 1].0 == i {
                        ei -= 1;
                        let t = edges[b][ei].1;
                        union(&mut live_buf, &live_in[t * w..(t + 1) * w]);
                    }
                    for &(ek, u) in evs_of(i).iter().rev() {
                        match ek {
                            EV_USE => set(&mut live_buf, u as usize),
                            EV_DEF | EV_ALLOC => clr(&mut live_buf, u as usize),
                            _ => {}
                        }
                    }
                }
            }
            let cur = &mut live_in[b * w..(b + 1) * w];
            if live_buf.as_slice() != cur {
                cur.copy_from_slice(&live_buf);
                for &p in &preds[b] {
                    dirty[p] = true;
                    changed = true;
                }
            }
        }
    }
    // Flat symmetric conflict bitmatrix: word-OR `live` into `adj[u]` at each write and at entry.
    let mut adj = vec![0u64; n_unb * w];
    let entry_live = &live_in[entry * w..(entry + 1) * w];
    for (wi, &word) in entry_live.iter().enumerate() {
        let mut m = word;
        while m != 0 {
            let t = m.trailing_zeros() as usize;
            m &= m - 1;
            let a = wi * 64 + t;
            let row = &mut adj[a * w..(a + 1) * w];
            for (r, &lv) in row.iter_mut().zip(entry_live) {
                *r |= lv;
            }
        }
    }
    for &b in &rpo {
        let (s, stp) = (flow.blocks[b].0, stop[b]);
        let ev_lo = ev_off[s] as usize;
        let ev_hi = ev_off[stp] as usize;
        if ev_data[ev_lo..ev_hi].iter().all(|&(k, _)| !matches!(k, EV_DEF | EV_PART | EV_ALLOC)) {
            continue;
        }
        live_buf.fill(0);
        let mut ei = edges[b].len();
        for i in (s..stp).rev() {
            while ei > 0 && edges[b][ei - 1].0 == i {
                ei -= 1;
                let t = edges[b][ei].1;
                union(&mut live_buf, &live_in[t * w..(t + 1) * w]);
            }
            let evs_i = evs_of(i);
            for &(k, u) in evs_i {
                if matches!(k, EV_DEF | EV_PART | EV_ALLOC) {
                    let row = &mut adj[u as usize * w..(u as usize + 1) * w];
                    for (r, &lv) in row.iter_mut().zip(&live_buf) {
                        *r |= lv;
                    }
                }
            }
            for &(ek, u) in evs_i.iter().rev() {
                match ek {
                    EV_USE => set(&mut live_buf, u as usize),
                    EV_DEF | EV_ALLOC => clr(&mut live_buf, u as usize),
                    _ => {}
                }
            }
        }
    }
    // Symmetrize and clear self-bits.
    for a in 0..n_unb {
        clr(&mut adj[a * w..(a + 1) * w], a);
        for wi in 0..w {
            let mut m = adj[a * w + wi];
            while m != 0 {
                let t = m.trailing_zeros() as usize;
                m &= m - 1;
                let b = wi * 64 + t;
                if b != a {
                    set(&mut adj[b * w..(b + 1) * w], a);
                }
            }
        }
    }
    Ok((adj, w))
}
