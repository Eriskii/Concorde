//! Merging the modules of parallel lowering shards (`worklist`, phase B). Every shard starts from a copy of the module
//! phase A built (the base) and only appends: functions, blocks, ops, rodata, data, imports, relocations,
//! thread-locals. The merged module is the base followed by each shard's appendix, in shard order, with every reference
//! into an appendix shifted: function and block ids, op positions, rodata and data offsets (appendices start at the same
//! offset modulo 4096 as in their shard, so alignments are kept), import ids (by name) and thread-local indices.
//!
//! A static first referenced in phase B may be referenced by several shards, each of which gave it room in its own
//! data appendix; it must exist once, so every shard's references to it go to the copy of the first shard that has it.
//! An instance several shards lowered (a generic instance two shards both need) is kept once too: each shard names its
//! new functions by canonical key (`canon.rs`), the first shard's copy is kept and every reference to a later copy goes
//! to it; the later copies' ops and blocks are left out. A root another shard owns is only declared by the shards that
//! call it (`FnRec::ext`): once every shard is laid out, their references go to the owner's copy, wherever it is. Kept
//! functions keep their order (shard by shard, by id), so the merged module depends on the shard count only.

use concorde_codegen::ir::{ModuleBuf, Op, RelocTarget, Tlv};
use concorde_codegen::opcodes::*;
use std::collections::HashMap;

/// Sizes of the base module (what every shard's module starts with).
#[derive(Clone, Copy, Debug)]
pub struct Base {
    pub ops: usize,
    pub funcs: usize,
    pub blocks: usize,
    pub rodata: usize,
    pub data: usize,
    pub imports: usize,
    pub relocs: usize,
    pub tlvs: usize,
    pub tdata: usize,
    pub tbss: u32,
    pub bound_words: u64,
}

impl Base {
    pub fn of(m: &ModuleBuf) -> Base {
        Base {
            ops: m.n_ops,
            funcs: m.n_funcs,
            blocks: m.n_blocks,
            rodata: m.rodata.len(),
            data: m.data.len(),
            imports: m.imports.len(),
            relocs: m.relocs.len(),
            tlvs: m.tlvs.len(),
            tdata: m.tdata.len(),
            tbss: m.tbss_len,
            bound_words: m.bound_words,
        }
    }
}

/// A copy of the base module `m` in a module of capacity `caps` (a shard's starting point).
pub fn fork(
    ctx: &concorde_gpu::MetalContext,
    m: &ModuleBuf,
    caps: concorde_codegen::ir::Caps,
) -> Result<ModuleBuf, String> {
    let mut n = ModuleBuf::new(ctx, caps)?;
    n.ops.as_mut_slice()[..m.n_ops].copy_from_slice(&m.ops.as_slice()[..m.n_ops]);
    n.func_first_op.as_mut_slice()[..m.n_funcs].copy_from_slice(&m.func_first_op.as_slice()[..m.n_funcs]);
    n.block_first_op.as_mut_slice()[..m.n_blocks].copy_from_slice(&m.block_first_op.as_slice()[..m.n_blocks]);
    n.n_ops = m.n_ops;
    n.n_funcs = m.n_funcs;
    n.n_blocks = m.n_blocks;
    n.entry_func = m.entry_func;
    n.bound_words = m.bound_words;
    n.rodata = m.rodata.clone();
    n.data = m.data.clone();
    n.imports = m.imports.clone();
    n.relocs = m.relocs.clone();
    n.tlvs = m.tlvs.clone();
    n.tdata = m.tdata.clone();
    n.tbss_len = m.tbss_len;
    Ok(n)
}

/// What a shard hands to the merge: its module, the statics it gave room to beyond the base, `(def, data offset,
/// size)`, and its new functions.
pub struct Appendix {
    pub m: ModuleBuf,
    pub statics: Vec<(u32, u32, u32)>,
    /// One per function the shard added, by id: the ops and blocks it occupies and its canonical key.
    pub funcs: Vec<FnRec>,
}

/// A function a shard added: its id, its ops and blocks (`lo..hi` each) and its canonical key (`None`: never shared).
pub struct FnRec {
    pub fid: u32,
    pub ops: (u32, u32),
    pub blocks: (u32, u32),
    pub key: Option<Vec<u32>>,
    /// Declared, not lowered: a root another shard owns (no ops or blocks; its references go to the owner's copy).
    pub ext: bool,
}

/// Where a shard's appendix went in the merged module: the merged id of each function it added, and which of them
/// were left out because an earlier shard has the same instance.
#[derive(Clone, Debug)]
pub struct Shift {
    pub base_funcs: u32,
    pub map: Vec<u32>,
    pub dropped: Vec<bool>,
}

impl Shift {
    /// The merged id of the shard's function `f`.
    pub fn func(&self, f: u32) -> u32 {
        if f < self.base_funcs { f } else { self.map[(f - self.base_funcs) as usize] }
    }

    /// Whether the shard's function `f` was left out (its references go to an earlier shard's copy).
    pub fn is_dropped(&self, f: u32) -> bool {
        f >= self.base_funcs && self.dropped[(f - self.base_funcs) as usize]
    }
}

/// A run of consecutive kept functions of a shard: its ops and blocks there, and where its ops go.
#[derive(Clone, Copy, Debug)]
struct Seg {
    ops: (u32, u32),
    blocks: (u32, u32),
    new_op: u32,
}

/// Offset `cur` rounded up so that it is congruent to `base_len` modulo 4096.
fn congruent(cur: usize, base_len: usize) -> usize {
    let want = base_len % 4096;
    let mut o = cur - cur % 4096 + want;
    if o < cur {
        o += 4096;
    }
    o
}

/// Where one shard's appendix goes: the start of each of its regions in the merged module.
struct Plan {
    base: Base,
    data: u32,
    rodata: u32,
    tlvs: u32,
    funcs: u32,
    blocks: u32,
    ops: u32,
    /// Statics this shard gave room to that an earlier shard has: `(offset, size, merged offset of the one copy)`.
    dups: Vec<(u32, u32, u32)>,
    /// Shard import id -> merged import id.
    imports: Vec<u32>,
    /// Merged id of each new function and block of the shard (blocks of left-out functions: `u32::MAX`).
    func_map: Vec<u32>,
    block_map: Vec<u32>,
    /// Merged first op of each new function that is kept (`u32::MAX` for the others).
    fn_first: Vec<u32>,
    segs: Vec<Seg>,
    /// Kept functions, blocks and ops.
    n_funcs: usize,
    n_blocks: usize,
    n_ops: usize,
}

impl Plan {
    fn dup(&self, o: u32) -> Option<(u32, u32, u32)> {
        let i = self.dups.partition_point(|d| d.0 <= o);
        (i > 0 && o < self.dups[i - 1].0 + self.dups[i - 1].1.max(1)).then(|| self.dups[i - 1])
    }
    fn data(&self, o: u32) -> u32 {
        if (o as usize) < self.base.data {
            return o;
        }
        match self.dup(o) {
            Some((so, _, c)) => c + (o - so),
            None => self.data + (o - self.base.data as u32),
        }
    }
    fn rodata(&self, o: u32) -> u32 {
        if (o as usize) < self.base.rodata { o } else { self.rodata + (o - self.base.rodata as u32) }
    }
    fn func(&self, f: u32) -> u32 {
        if (f as usize) < self.base.funcs { f } else { self.func_map[f as usize - self.base.funcs] }
    }
    fn block(&self, b: u32) -> u32 {
        if (b as usize) < self.base.blocks { b } else { self.block_map[b as usize - self.base.blocks] }
    }
    fn tlv(&self, i: u32) -> u32 {
        if (i as usize) < self.base.tlvs { i } else { self.tlvs + (i - self.base.tlvs as u32) }
    }
    fn op(&self, mut op: Op) -> Op {
        match op.code {
            OP_CALL | OP_FUNCADDR => op.a = self.func(op.a),
            OP_BR => op.a = self.block(op.a),
            OP_JMPNZ | OP_JMPZ => op.b = self.block(op.b),
            OP_JMP_EQ..=OP_JMP_SLE => op.d = self.block(op.d),
            OP_GLOBALADDR => op.a = if op.flags & 1 != 0 { self.rodata(op.a) } else { self.data(op.a) },
            OP_CALLEXT => op.a = self.imports[op.a as usize],
            OP_TLSADDR => op.a = self.tlv(op.a),
            _ => {}
        }
        op
    }
}

/// `v` cut into consecutive mutable pieces of the given lengths.
fn split_mut<'v, T>(mut v: &'v mut [T], lens: &[usize]) -> Vec<&'v mut [T]> {
    let mut out = vec![];
    for &l in lens {
        let (a, b) = v.split_at_mut(l);
        out.push(a);
        v = b;
    }
    out
}

/// Whether the shard's function records cover its new functions, ops and blocks exactly, in order (then left-out
/// functions can be cut out); otherwise nothing of this shard is left out.
fn tiles(base: Base, sh: &Appendix) -> bool {
    let m = &sh.m;
    let (mut f, mut o, mut b) = (base.funcs as u32, base.ops as u32, base.blocks as u32);
    for r in &sh.funcs {
        if r.fid != f || r.ops.0 != o || r.blocks.0 != b || r.ops.1 < r.ops.0 || r.blocks.1 < r.blocks.0 {
            return false;
        }
        (f, o, b) = (f + 1, r.ops.1, r.blocks.1);
    }
    (f as usize, o as usize, b as usize) == (m.n_funcs, m.n_ops, m.n_blocks)
}

/// Decides which of the shard's functions are kept (their merged ids from `next`) and which go to an earlier copy
/// (`canon`), and lays out the kept ones' ops and blocks from `ops`, `blocks`. The shard's `ext` functions are left out
/// with merged id `u32::MAX`, for `merge` to fill in.
fn plan_funcs(
    base: Base,
    sh: &Appendix,
    canon: &mut HashMap<Vec<u32>, u32>,
    plan: &mut Plan,
    dropped: &mut Vec<bool>,
) -> Result<(), String> {
    let m = &sh.m;
    let (next_f, next_o, next_b) = (plan.funcs, plan.ops, plan.blocks);
    let new_funcs = m.n_funcs - base.funcs;
    plan.func_map = vec![u32::MAX; new_funcs];
    plan.block_map = vec![u32::MAX; m.n_blocks - base.blocks];
    plan.fn_first = vec![u32::MAX; new_funcs];
    *dropped = vec![false; new_funcs];
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    if !tiles(base, sh) {
        if sh.funcs.iter().any(|r| r.ext) {
            return Err("lowering shard: its function records do not tile its module, and it calls other shards' \
                        roots"
                .into());
        }
        // Everything is kept, as one run; keys are still registered so later shards can use these copies.
        for (i, x) in plan.func_map.iter_mut().enumerate() {
            *x = next_f + i as u32;
            plan.fn_first[i] = ffo[base.funcs + i].wrapping_sub(base.ops as u32).wrapping_add(next_o);
        }
        for (i, x) in plan.block_map.iter_mut().enumerate() {
            *x = next_b + i as u32;
        }
        for r in &sh.funcs {
            if let Some(k) = &r.key {
                canon.entry(k.clone()).or_insert(plan.func_map[r.fid as usize - base.funcs]);
            }
        }
        plan.segs = vec![Seg {
            ops: (base.ops as u32, m.n_ops as u32),
            blocks: (base.blocks as u32, m.n_blocks as u32),
            new_op: next_o,
        }];
        (plan.n_funcs, plan.n_blocks, plan.n_ops) = (new_funcs, m.n_blocks - base.blocks, m.n_ops - base.ops);
        return Ok(());
    }
    let (mut f, mut o, mut b) = (next_f, next_o, next_b);
    for r in &sh.funcs {
        let i = r.fid as usize - base.funcs;
        if r.ext {
            dropped[i] = true;
            continue;
        }
        if let Some(&c) = r.key.as_ref().and_then(|k| canon.get(k)) {
            plan.func_map[i] = c;
            dropped[i] = true;
            continue;
        }
        plan.func_map[i] = f;
        plan.fn_first[i] = ffo[r.fid as usize].wrapping_sub(r.ops.0).wrapping_add(o);
        if let Some(k) = &r.key {
            canon.insert(k.clone(), f);
        }
        f += 1;
        for blk in r.blocks.0..r.blocks.1 {
            plan.block_map[blk as usize - base.blocks] = b + (blk - r.blocks.0);
        }
        match plan.segs.last_mut() {
            Some(sg) if sg.ops.1 == r.ops.0 && sg.blocks.1 == r.blocks.0 => {
                sg.ops.1 = r.ops.1;
                sg.blocks.1 = r.blocks.1;
            }
            _ => plan.segs.push(Seg { ops: r.ops, blocks: r.blocks, new_op: o }),
        }
        o += r.ops.1 - r.ops.0;
        b += r.blocks.1 - r.blocks.0;
    }
    plan.n_funcs = (f - next_f) as usize;
    plan.n_blocks = (b - next_b) as usize;
    plan.n_ops = (o - next_o) as usize;
    Ok(())
}

/// Appends every shard's appendix to `out` (which holds the base, with room for everything), each function a shard
/// shares with an earlier one left out. Returns where each shard's functions went. The byte images, imports and
/// thread-locals are laid out first; then each shard's kept ops, function and block starts are copied and rewritten on
/// a thread of their own (their destinations do not overlap).
pub fn merge(out: &mut ModuleBuf, base: Base, shards: &[Appendix]) -> Result<Vec<Shift>, String> {
    let mut canon: HashMap<u32, u32> = HashMap::new();
    let mut fn_canon: HashMap<Vec<u32>, u32> = HashMap::new();
    let mut plans = vec![];
    let mut drops = vec![];
    for sh in shards {
        let m = &sh.m;
        let d_base = congruent(out.data.len(), base.data);
        out.data.resize(d_base, 0);
        out.data.extend_from_slice(&m.data[base.data..]);
        let r_base = congruent(out.rodata.len(), base.rodata);
        out.rodata.resize(r_base, 0);
        out.rodata.extend_from_slice(&m.rodata[base.rodata..]);
        let mut plan = Plan {
            base,
            data: d_base as u32,
            rodata: r_base as u32,
            tlvs: out.tlvs.len() as u32,
            funcs: out.n_funcs as u32,
            blocks: out.n_blocks as u32,
            ops: out.n_ops as u32,
            dups: vec![],
            imports: (0..base.imports as u32).collect(),
            func_map: vec![],
            block_map: vec![],
            fn_first: vec![],
            segs: vec![],
            n_funcs: 0,
            n_blocks: 0,
            n_ops: 0,
        };
        let mut dropped = vec![];
        plan_funcs(base, sh, &mut fn_canon, &mut plan, &mut dropped)?;
        if out.n_ops + plan.n_ops > out.ops.len()
            || out.n_funcs + plan.n_funcs > out.func_first_op.len()
            || out.n_blocks + plan.n_blocks > out.block_first_op.len()
        {
            return Err("merged module capacity exceeded".into());
        }
        // Statics: the first shard's copy is the one; the others' ranges are redirected to it.
        for &(def, off, size) in &sh.statics {
            if (off as usize) < base.data {
                continue;
            }
            match canon.get(&def) {
                Some(&c) => plan.dups.push((off, size, c)),
                None => {
                    canon.insert(def, plan.data(off));
                }
            }
        }
        plan.dups.sort_unstable();
        for name in &m.imports[base.imports..] {
            plan.imports.push(out.import(name).0);
        }
        let td_base = congruent(out.tdata.len(), base.tdata) as u32;
        out.tdata.resize(td_base as usize, 0);
        out.tdata.extend_from_slice(&m.tdata[base.tdata..]);
        let tb_base = out.tbss_len.next_multiple_of(16) + base.tbss % 16;
        for t in &m.tlvs[base.tlvs..] {
            let off = if t.zero { tb_base + (t.off - base.tbss) } else { td_base + (t.off - base.tdata as u32) };
            out.tlvs.push(Tlv { zero: t.zero, off });
        }
        out.tbss_len = out.tbss_len.max(tb_base + (m.tbss_len - base.tbss));
        out.n_ops += plan.n_ops;
        out.n_funcs += plan.n_funcs;
        out.n_blocks += plan.n_blocks;
        out.bound_words += m.bound_words - base.bound_words;
        drops.push(dropped);
        plans.push(plan);
    }
    // Calls of other shards' roots go to the owners' copies.
    for (sh, plan) in shards.iter().zip(&mut plans) {
        for r in sh.funcs.iter().filter(|r| r.ext) {
            let c = r.key.as_ref().and_then(|k| fn_canon.get(k));
            plan.func_map[r.fid as usize - base.funcs] =
                *c.ok_or("lowering shards: a root a shard called was not lowered by the shard that owns it")?;
        }
    }
    let shifts: Vec<Shift> = plans
        .iter()
        .zip(drops)
        .map(|(p, dropped)| Shift { base_funcs: base.funcs as u32, map: p.func_map.clone(), dropped })
        .collect();
    // Ops, function and block starts: disjoint destinations, one thread per shard.
    let op_lens: Vec<usize> = plans.iter().map(|p| p.n_ops).collect();
    let fn_lens: Vec<usize> = plans.iter().map(|p| p.n_funcs).collect();
    let bl_lens: Vec<usize> = plans.iter().map(|p| p.n_blocks).collect();
    let (o0, f0, b0) = (plans.first().map_or(0, |p| p.ops as usize), base.funcs, base.blocks);
    let ops = split_mut(&mut out.ops.as_mut_slice()[o0..], &op_lens);
    let fns =
        split_mut(&mut out.func_first_op.as_mut_slice()[plans.first().map_or(f0, |p| p.funcs as usize)..], &fn_lens);
    let bls =
        split_mut(&mut out.block_first_op.as_mut_slice()[plans.first().map_or(b0, |p| p.blocks as usize)..], &bl_lens);
    // The shards' source columns, as plain slices (the Metal buffers stay on this thread).
    let srcs: Vec<(&[Op], &[u32])> = shards
        .iter()
        .map(|sh| {
            let m = &sh.m;
            (&m.ops.as_slice()[..m.n_ops], &m.block_first_op.as_slice()[..m.n_blocks])
        })
        .collect();
    std::thread::scope(|sc| {
        for ((((src, plan), ops), fns), bls) in srcs.iter().zip(&plans).zip(ops).zip(fns).zip(bls) {
            sc.spawn(move || {
                let (ops0, fns0, bls0) = (plan.ops, plan.funcs, plan.blocks);
                for sg in &plan.segs {
                    let shift = |p: u32| p.wrapping_sub(sg.ops.0).wrapping_add(sg.new_op);
                    let d = (sg.new_op - ops0) as usize;
                    for (k, s) in src.0[sg.ops.0 as usize..sg.ops.1 as usize].iter().enumerate() {
                        ops[d + k] = plan.op(*s);
                    }
                    for blk in sg.blocks.0..sg.blocks.1 {
                        let mb = plan.block_map[blk as usize - plan.base.blocks];
                        bls[(mb - bls0) as usize] = shift(src.1[blk as usize]);
                    }
                }
                for (&mf, &first) in plan.func_map.iter().zip(&plan.fn_first) {
                    if first != u32::MAX {
                        fns[(mf - fns0) as usize] = first;
                    }
                }
            });
        }
    });
    for (sh, plan) in shards.iter().zip(&plans) {
        for r in &sh.m.relocs[base.relocs..] {
            if (r.at as usize) >= base.data && plan.dup(r.at).is_some() {
                continue;
            }
            let target = match r.target {
                RelocTarget::Func(f) => RelocTarget::Func(concorde_codegen::ir::FuncId(plan.func(f.0))),
                RelocTarget::Rodata(o) => RelocTarget::Rodata(plan.rodata(o)),
                RelocTarget::Data(o) => RelocTarget::Data(plan.data(o)),
            };
            out.relocs.push(concorde_codegen::ir::Reloc { at: plan.data(r.at), target, addend: r.addend });
        }
    }
    Ok(shifts)
}
