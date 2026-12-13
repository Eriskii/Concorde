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

/// The far area (bytes of frame objects of more than 16 bytes) from which a function is lowered again for colouring
/// (`CONCORDE_COLOUR_MIN`; `CONCORDE_COLOUR=0` turns colouring off).
pub fn colour_min() -> Option<u32> {
    static MIN: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        if std::env::var_os("CONCORDE_COLOUR").is_some_and(|v| v == "0") {
            return None;
        }
        Some(std::env::var("CONCORDE_COLOUR_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(32 << 10))
    })
}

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
            scratch: [0; 2],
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
        let conflicts = colour_conflicts(&flow, entry, &c.events, n, &borrowed)?;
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
            busy.clear();
            busy.extend(placed.iter().filter(|&&p| conflicts.contains_key(&(o.min(p), o.max(p)))).map(|&p| {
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
        if std::env::var_os("CONCORDE_COLOUR_DEBUG").is_some() {
            let first = flow.base;
            eprintln!("colour: {} objects, area {area}", n);
            for o in 0..n {
                eprintln!("  obj{o} {}B at {} {}", c.objs[o].size, at[o], if borrowed[o] { "borrowed" } else { "" });
            }
            let mut ps: Vec<_> = conflicts.keys().collect();
            ps.sort();
            eprintln!("  conflicts {ps:?}");
            for (i, op) in flow.ops.iter().enumerate() {
                let ev: Vec<String> = c
                    .events
                    .iter()
                    .filter(|e| e.0 as usize == first + i)
                    .map(|e| {
                        format!(
                            "{}:{}",
                            ["use", "def", "part", "borrow", "dead", "move", "alloc", "deadall"][e.1 as usize],
                            e.2
                        )
                    })
                    .collect();
                let blk = flow.blocks.iter().position(|b| b.0 == i).map_or(String::new(), |b| format!("B{b}:"));
                eprintln!(
                    "{blk:>6} {i:5} op{:<3} t{} f{} d{} a{} b{} {}",
                    op.code,
                    op.ty,
                    op.flags,
                    op.d,
                    op.a,
                    op.b,
                    ev.join(" ")
                );
            }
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

/// The pairs of unborrowed objects (smaller first) live at the same time. An object is live from a write of it to the
/// last read after it; the pairs are found where one of them is written (the other then live after the write, the
/// last write before any point both are live at), and at the entry.
#[allow(clippy::needless_range_loop)]
fn colour_conflicts(
    flow: &Flow,
    entry: usize,
    events: &[(u32, u8, u32)],
    n: usize,
    borrowed: &[bool],
) -> R<FxMap<(usize, usize), ()>> {
    let ops = &flow.ops;
    let nb = flow.blocks.len();
    let w = n.div_ceil(64).max(1);
    let mut evs: Vec<Vec<(u8, u32)>> = vec![vec![]; ops.len() + 1];
    // (Reads and writes of unborrowed objects: the ends of storage say nothing more of them; an `EV_DEADALL`'s
    // operand is no object.)
    for &(at, kind, o) in events {
        let i = at as usize;
        if matches!(kind, EV_USE | EV_DEF | EV_PART | EV_ALLOC)
            && i >= flow.base
            && i - flow.base <= ops.len()
            && !borrowed[o as usize]
        {
            evs[i - flow.base].push((kind, o));
        }
    }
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
    // Backward liveness of the objects' bytes: a read makes an object live, a whole write (or its making) ends it.
    let transfer = |i: usize, live: &mut [u64]| {
        for &(k, o) in evs[i].iter().rev() {
            match k {
                EV_USE => set(live, o as usize),
                EV_DEF | EV_ALLOC => clr(live, o as usize),
                _ => {}
            }
        }
    };
    let block_live = |b: usize, live_in: &Vec<Vec<u64>>, out: Option<&mut Vec<Vec<u64>>>| -> Vec<u64> {
        let (s, _) = flow.blocks[b];
        let mut live = vec![0u64; w];
        let mut ei = edges[b].len();
        let mut after: Vec<Vec<u64>> = vec![];
        for i in (s..stop[b]).rev() {
            while ei > 0 && edges[b][ei - 1].0 == i {
                ei -= 1;
                union(&mut live, &live_in[edges[b][ei].1]);
            }
            if out.is_some() {
                after.push(live.clone());
            }
            transfer(i, &mut live);
        }
        if let Some(o) = out {
            after.reverse();
            *o = after;
        }
        live
    };
    let mut preds: Vec<Vec<usize>> = vec![vec![]; nb];
    for b in 0..nb {
        for &(_, t) in &edges[b] {
            if !preds[t].contains(&b) {
                preds[t].push(b);
            }
        }
    }
    let mut live_in: Vec<Vec<u64>> = vec![vec![0; w]; nb];
    let mut work: Vec<usize> = (0..nb).collect();
    let mut queued = vec![true; nb];
    let mut visits = vec![0usize; nb];
    while let Some(b) = work.pop() {
        queued[b] = false;
        visits[b] += 1;
        if visits[b] > MAX_VISITS {
            return Err("colouring: liveness does not settle".into());
        }
        let l = block_live(b, &live_in, None);
        if l != live_in[b] {
            live_in[b] = l;
            for &p in &preds[b] {
                if !queued[p] {
                    queued[p] = true;
                    work.push(p);
                }
            }
        }
    }
    // The pairs: at each write, the written object against every other object live after the op; at the entry, the
    // objects live there pairwise.
    let mut pairs: FxMap<(usize, usize), ()> = FxMap::default();
    let mut add = |a: usize, b: usize| {
        if a != b {
            pairs.insert((a.min(b), a.max(b)), ());
        }
    };
    let entry_live: Vec<usize> = (0..n).filter(|&o| bit(&live_in[entry], o)).collect();
    for (x, &a) in entry_live.iter().enumerate() {
        for &b in &entry_live[x + 1..] {
            add(a, b);
        }
    }
    let mut after: Vec<Vec<u64>> = vec![];
    for b in 0..nb {
        let (s, _) = flow.blocks[b];
        if evs[s..stop[b]].iter().all(|e| e.iter().all(|&(k, _)| !matches!(k, EV_DEF | EV_PART | EV_ALLOC))) {
            continue;
        }
        block_live(b, &live_in, Some(&mut after));
        for i in s..stop[b] {
            for &(k, o) in &evs[i] {
                if matches!(k, EV_DEF | EV_PART | EV_ALLOC) {
                    let live = &after[i - s];
                    for (wi, &word) in live.iter().enumerate() {
                        let mut m = word;
                        while m != 0 {
                            let t = m.trailing_zeros() as usize;
                            m &= m - 1;
                            add(o as usize, wi * 64 + t);
                        }
                    }
                }
            }
        }
    }
    Ok(pairs)
}
