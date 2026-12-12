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
//!
//! A function the flat path lowered (`flat/`) has its ops and blocks in the build's flat output instead of its shard's
//! module; its record says so (`FnRec::flat`), and it is laid out in record order like the others.
//!
//! `Merger::add` lays out one shard at a time, in shard order, without touching the merged module, so the driver plans
//! each shard as soon as it and every earlier one have finished, while later shards still run; `Merger::finish` then
//! writes the merged module.

use concorde_codegen::ir::{LPAD_CATCH, ModuleBuf, Op, RelocTarget, Tlv};
use concorde_codegen::opcodes::*;
use concorde_ty::solve_cpu::tcx::FxMap;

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
    n.personality = m.personality;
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

/// A function a shard added or lowered: its id, its ops and blocks (`lo..hi` each) and its canonical key (`None`:
/// never shared). A function of the base (declared before the shards started, below `Base::funcs`) that the shard lowered
/// keeps its id.
pub struct FnRec {
    pub fid: u32,
    pub ops: (u32, u32),
    pub blocks: (u32, u32),
    pub key: Option<Vec<u32>>,
    /// Declared, not lowered: a root another shard owns (no ops or blocks; its references go to the owner's copy).
    pub ext: bool,
    /// Lowered by the flat path: `ops` and `blocks` are in the build's flat output (`flat::FlatOut`).
    pub flat: bool,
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

/// A run of consecutive kept functions of a shard: its ops and blocks there, and where its ops and blocks go (both stay
/// consecutive).
#[derive(Clone, Copy, Debug)]
struct Seg {
    ops: (u32, u32),
    blocks: (u32, u32),
    new_op: u32,
    new_block: u32,
    /// The run is in the shard's flat output (ops, blocks and block starts there).
    flat: bool,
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
    tdata: u32,
    tlvs: u32,
    funcs: u32,
    blocks: u32,
    ops: u32,
    /// Statics this shard gave room to that an earlier shard has: `(offset, size, merged offset of the one copy)`.
    dups: Vec<(u32, u32, u32)>,
    /// Shard import id -> merged import id.
    imports: Vec<u32>,
    /// Merged id of each new function of the shard (a block's comes from its `Seg`).
    func_map: Vec<u32>,
    /// Merged first op of each new function that is kept (`u32::MAX` for the others).
    fn_first: Vec<u32>,
    /// Functions of the base this shard lowered, with their merged first op.
    base_first: Vec<(u32, u32)>,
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
    /// The merged id of block `b`; `sg` is the run being copied, which holds nearly every block its ops name.
    fn block(&self, sg: &Seg, b: u32) -> u32 {
        // (Block ids of the flat output are its own, from 0.)
        if !sg.flat && (b as usize) < self.base.blocks {
            return b;
        }
        if (sg.blocks.0..sg.blocks.1).contains(&b) {
            return sg.new_block + (b - sg.blocks.0);
        }
        let hit = |s: &&Seg| s.flat == sg.flat && (s.blocks.0..s.blocks.1).contains(&b);
        self.segs.iter().find(hit).map_or(u32::MAX, |s| s.new_block + (b - s.blocks.0))
    }
    fn tlv(&self, i: u32) -> u32 {
        if (i as usize) < self.base.tlvs { i } else { self.tlvs + (i - self.base.tlvs as u32) }
    }
    fn op(&self, sg: &Seg, mut op: Op) -> Op {
        // A call's landing pad (block + 1, `LPAD_CATCH`).
        if matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) && op.b & !LPAD_CATCH != 0 {
            op.b = (self.block(sg, (op.b & !LPAD_CATCH) - 1) + 1) | (op.b & LPAD_CATCH);
        }
        match op.code {
            OP_CALL | OP_FUNCADDR => op.a = self.func(op.a),
            OP_BR => op.a = self.block(sg, op.a),
            OP_JMPNZ | OP_JMPZ => op.b = self.block(sg, op.b),
            OP_JMP_EQ..=OP_JMP_SLE => op.d = self.block(sg, op.d),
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

/// Whether the shard's function records, in their order, cover its new ops and blocks exactly, name each new function
/// once and each base function at most once (lowered, not declared): then left-out functions can be cut out. Otherwise
/// nothing of this shard is left out.
fn tiles(base: Base, sh: &Appendix) -> bool {
    let m = &sh.m;
    let (mut o, mut b) = (base.ops as u32, base.blocks as u32);
    let mut named = vec![false; m.n_funcs];
    for r in &sh.funcs {
        let f = r.fid as usize;
        if r.ops.1 < r.ops.0 || r.blocks.1 < r.blocks.0 {
            return false;
        }
        // (Flat functions are wherever the flat output has them.)
        if !r.flat {
            if r.ops.0 != o || r.blocks.0 != b {
                return false;
            }
            (o, b) = (r.ops.1, r.blocks.1);
        }
        if f >= m.n_funcs || named[f] || (f < base.funcs && r.ext) || (r.flat && r.ext) {
            return false;
        }
        named[f] = true;
    }
    (o as usize, b as usize) == (m.n_ops, m.n_blocks) && named[base.funcs..].iter().all(|&n| n)
}

/// Decides which of the shard's functions are kept (their merged ids from `next`) and which go to an earlier copy
/// (`canon`), and lays out the kept ones' ops and blocks from `ops`, `blocks`. The shard's `ext` functions are left out
/// with merged id `u32::MAX`, for `finish` to fill in. The keys of kept functions move into `canon`.
fn plan_funcs(
    base: Base,
    sh: &mut Appendix,
    canon: &mut FxMap<Vec<u32>, u32>,
    plan: &mut Plan,
    dropped: &mut Vec<bool>,
) -> Result<(), String> {
    let (next_f, next_o, next_b) = (plan.funcs, plan.ops, plan.blocks);
    let shape_ok = tiles(base, sh);
    let (m, funcs) = (&sh.m, &mut sh.funcs);
    let new_funcs = m.n_funcs - base.funcs;
    plan.func_map = vec![u32::MAX; new_funcs];
    plan.fn_first = vec![u32::MAX; new_funcs];
    *dropped = vec![false; new_funcs];
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    if !shape_ok {
        if funcs.iter().any(|r| r.ext || r.flat || (r.fid as usize) < base.funcs) {
            return Err("lowering shard: its function records do not tile its module, and it calls other shards' \
                        roots"
                .into());
        }
        // Everything is kept, as one run; keys are still registered so later shards can use these copies.
        for (i, x) in plan.func_map.iter_mut().enumerate() {
            *x = next_f + i as u32;
            plan.fn_first[i] = ffo[base.funcs + i].wrapping_sub(base.ops as u32).wrapping_add(next_o);
        }
        for r in funcs.iter_mut() {
            if let Some(k) = r.key.take() {
                canon.entry(k).or_insert(plan.func_map[r.fid as usize - base.funcs]);
            }
        }
        plan.segs = vec![Seg {
            ops: (base.ops as u32, m.n_ops as u32),
            blocks: (base.blocks as u32, m.n_blocks as u32),
            new_op: next_o,
            new_block: next_b,
            flat: false,
        }];
        (plan.n_funcs, plan.n_blocks, plan.n_ops) = (new_funcs, m.n_blocks - base.blocks, m.n_ops - base.ops);
        return Ok(());
    }
    let (mut f, mut o, mut b) = (next_f, next_o, next_b);
    for r in funcs.iter_mut() {
        if (r.fid as usize) < base.funcs {
            // A base function this shard lowered (the only copy): it keeps its id.
            plan.base_first.push((r.fid, ffo[r.fid as usize].wrapping_sub(r.ops.0).wrapping_add(o)));
            if let Some(k) = r.key.take() {
                canon.entry(k).or_insert(r.fid);
            }
            push_seg(&mut plan.segs, r, o, b);
            o += r.ops.1 - r.ops.0;
            b += r.blocks.1 - r.blocks.0;
            continue;
        }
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
        if let Some(k) = r.key.take() {
            canon.insert(k, f);
        }
        f += 1;
        push_seg(&mut plan.segs, r, o, b);
        o += r.ops.1 - r.ops.0;
        b += r.blocks.1 - r.blocks.0;
    }
    plan.n_funcs = (f - next_f) as usize;
    plan.n_blocks = (b - next_b) as usize;
    plan.n_ops = (o - next_o) as usize;
    Ok(())
}

/// Appends the record `r`'s ops and blocks to the runs, at `o` and `b` in the merged module.
fn push_seg(segs: &mut Vec<Seg>, r: &FnRec, o: u32, b: u32) {
    match segs.last_mut() {
        Some(sg) if sg.flat == r.flat && sg.ops.1 == r.ops.0 && sg.blocks.1 == r.blocks.0 => {
            sg.ops.1 = r.ops.1;
            sg.blocks.1 = r.blocks.1;
        }
        _ => segs.push(Seg { ops: r.ops, blocks: r.blocks, new_op: o, new_block: b, flat: r.flat }),
    }
}

/// Lays out the shards' appendices after the base, one at a time and in shard order (`add`), each function a shard
/// shares with an earlier one left out; `finish` writes them into the merged module. The byte images, imports and
/// thread-locals are laid out by `add`; `finish` copies them, then each shard's kept ops, function and block starts on a
/// thread of their own (their destinations do not overlap).
pub struct Merger {
    base: Base,
    /// The merged module's capacities (ops, functions, blocks).
    caps: (usize, usize, usize),
    /// Merged sizes so far.
    data: usize,
    rodata: usize,
    tdata: usize,
    tbss: u32,
    n_ops: usize,
    n_funcs: usize,
    n_blocks: usize,
    bound_words: u64,
    /// Thread-locals and imports the shards add, after the base's, and every import's merged id by name.
    tlvs: Vec<Tlv>,
    n_tlvs: usize,
    imports: Vec<String>,
    import_ids: FxMap<String, u32>,
    /// Merged data offset of each static first laid out in phase B, and merged id of each canonical key.
    statics: FxMap<u32, u32>,
    fn_canon: FxMap<Vec<u32>, u32>,
    plans: Vec<Plan>,
    drops: Vec<Vec<bool>>,
}

impl Merger {
    /// A merge into `out`, which holds the base (and has room for everything). `out` is not changed before `finish`.
    pub fn new(out: &ModuleBuf, base: Base) -> Merger {
        Merger {
            base,
            caps: (out.ops.len(), out.func_first_op.len(), out.block_first_op.len()),
            data: out.data.len(),
            rodata: out.rodata.len(),
            tdata: out.tdata.len(),
            tbss: out.tbss_len,
            n_ops: out.n_ops,
            n_funcs: out.n_funcs,
            n_blocks: out.n_blocks,
            bound_words: out.bound_words,
            tlvs: vec![],
            n_tlvs: out.tlvs.len(),
            imports: vec![],
            import_ids: out.imports.iter().enumerate().map(|(i, n)| (n.clone(), i as u32)).collect(),
            statics: FxMap::default(),
            fn_canon: FxMap::default(),
            plans: vec![],
            drops: vec![],
        }
    }

    /// Lays out the next shard's appendix (shards are added in shard order). Takes the keys of its kept functions.
    pub fn add(&mut self, sh: &mut Appendix) -> Result<(), String> {
        let base = self.base;
        let (d_base, r_base) = (congruent(self.data, base.data), congruent(self.rodata, base.rodata));
        let td_base = congruent(self.tdata, base.tdata);
        let mut plan = Plan {
            base,
            data: d_base as u32,
            rodata: r_base as u32,
            tdata: td_base as u32,
            tlvs: (self.n_tlvs + self.tlvs.len()) as u32,
            funcs: self.n_funcs as u32,
            blocks: self.n_blocks as u32,
            ops: self.n_ops as u32,
            dups: vec![],
            imports: (0..base.imports as u32).collect(),
            func_map: vec![],
            fn_first: vec![],
            base_first: vec![],
            segs: vec![],
            n_funcs: 0,
            n_blocks: 0,
            n_ops: 0,
        };
        let mut dropped = vec![];
        plan_funcs(base, sh, &mut self.fn_canon, &mut plan, &mut dropped)?;
        if self.n_ops + plan.n_ops > self.caps.0
            || self.n_funcs + plan.n_funcs > self.caps.1
            || self.n_blocks + plan.n_blocks > self.caps.2
        {
            return Err("merged module capacity exceeded".into());
        }
        let m = &sh.m;
        self.data = d_base + (m.data.len() - base.data);
        self.rodata = r_base + (m.rodata.len() - base.rodata);
        self.tdata = td_base + (m.tdata.len() - base.tdata);
        // Statics: the first shard's copy is the one; the others' ranges are redirected to it.
        for &(def, off, size) in &sh.statics {
            if (off as usize) < base.data {
                continue;
            }
            match self.statics.get(&def) {
                Some(&c) => plan.dups.push((off, size, c)),
                None => {
                    self.statics.insert(def, plan.data(off));
                }
            }
        }
        plan.dups.sort_unstable();
        for name in &m.imports[base.imports..] {
            let next = (self.import_ids.len()) as u32;
            let id = *self.import_ids.entry(name.clone()).or_insert_with(|| {
                self.imports.push(name.clone());
                next
            });
            plan.imports.push(id);
        }
        let tb_base = self.tbss.next_multiple_of(16) + base.tbss % 16;
        for t in &m.tlvs[base.tlvs..] {
            let off = if t.zero { tb_base + (t.off - base.tbss) } else { td_base as u32 + (t.off - base.tdata as u32) };
            self.tlvs.push(Tlv { zero: t.zero, off });
        }
        self.tbss = self.tbss.max(tb_base + (m.tbss_len - base.tbss));
        self.n_ops += plan.n_ops;
        self.n_funcs += plan.n_funcs;
        self.n_blocks += plan.n_blocks;
        self.bound_words += m.bound_words - base.bound_words;
        self.drops.push(dropped);
        self.plans.push(plan);
        Ok(())
    }

    /// Writes the shards added (`shards`, the same appendices in the same order) into `out`. A function a shard only
    /// declared (`FnRec::ext`) goes to the copy `resolve(shard, id)` names (a shard and its id for the function; that
    /// shard lowered it), else to the copy with its canonical key. Returns where each shard's functions went, and the
    /// merged data offset of each static first laid out by a shard.
    pub fn finish(
        self,
        out: &mut ModuleBuf,
        shards: &[Appendix],
        resolve: &dyn Fn(usize, u32) -> Option<(usize, u32)>,
        flat: Option<&crate::flat::FlatOut>,
    ) -> Result<(Vec<Shift>, FxMap<u32, u32>), String> {
        let Merger { base, mut plans, drops, fn_canon, statics, .. } = self;
        let span = concorde_cpu::trace::span("merge: images");
        for (sh, plan) in shards.iter().zip(&plans) {
            let m = &sh.m;
            out.data.resize(plan.data as usize, 0);
            out.data.extend_from_slice(&m.data[base.data..]);
            out.rodata.resize(plan.rodata as usize, 0);
            out.rodata.extend_from_slice(&m.rodata[base.rodata..]);
            out.tdata.resize(plan.tdata as usize, 0);
            out.tdata.extend_from_slice(&m.tdata[base.tdata..]);
        }
        out.tlvs.extend(self.tlvs);
        out.imports.extend(self.imports);
        out.tbss_len = self.tbss;
        (out.n_ops, out.n_funcs, out.n_blocks, out.bound_words) =
            (self.n_ops, self.n_funcs, self.n_blocks, self.bound_words);
        drop(span);
        let span = concorde_cpu::trace::span("merge: declared-only functions");
        // Calls of functions other shards lowered go to their copies.
        let mut ext = vec![];
        for (s, sh) in shards.iter().enumerate() {
            for r in sh.funcs.iter().filter(|r| r.ext) {
                let c = match resolve(s, r.fid) {
                    Some((_, f2)) if (f2 as usize) < base.funcs => Some(f2),
                    Some((s2, f2)) => plans.get(s2).and_then(|p| p.func_map.get(f2 as usize - base.funcs)).copied(),
                    None => r.key.as_ref().and_then(|k| fn_canon.get(k)).copied(),
                };
                let c = c.filter(|&c| c != u32::MAX);
                ext.push((
                    s,
                    r.fid,
                    c.ok_or("lowering shards: a function a shard called was not lowered by any shard")?,
                ));
            }
        }
        for (s, f, c) in ext {
            plans[s].func_map[f as usize - base.funcs] = c;
        }
        let shifts: Vec<Shift> = plans
            .iter()
            .zip(drops)
            .map(|(p, dropped)| Shift { base_funcs: base.funcs as u32, map: p.func_map.clone(), dropped })
            .collect();
        drop(span);
        let span = concorde_cpu::trace::span("merge: ops");
        copy_ops(out, base, shards, &plans, flat);
        drop(span);
        let _span = concorde_cpu::trace::span("merge: relocations");
        for plan in &plans {
            for &(f, first) in &plan.base_first {
                out.func_first_op.as_mut_slice()[f as usize] = first;
            }
        }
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
        Ok((shifts, statics))
    }
}

/// Copies and rewrites each shard's kept ops, function and block starts into `out` (disjoint destinations, one thread
/// per shard).
fn copy_ops(out: &mut ModuleBuf, base: Base, shards: &[Appendix], plans: &[Plan], flat: Option<&crate::flat::FlatOut>) {
    let op_lens: Vec<usize> = plans.iter().map(|p| p.n_ops).collect();
    let fn_lens: Vec<usize> = plans.iter().map(|p| p.n_funcs).collect();
    let bl_lens: Vec<usize> = plans.iter().map(|p| p.n_blocks).collect();
    let (o0, f0, b0) = (plans.first().map_or(0, |p| p.ops as usize), base.funcs, base.blocks);
    let ops = split_mut(&mut out.ops.as_mut_slice()[o0..], &op_lens);
    let fns =
        split_mut(&mut out.func_first_op.as_mut_slice()[plans.first().map_or(f0, |p| p.funcs as usize)..], &fn_lens);
    let bls =
        split_mut(&mut out.block_first_op.as_mut_slice()[plans.first().map_or(b0, |p| p.blocks as usize)..], &bl_lens);
    // The shards' source columns, as plain slices (the Metal buffers stay on this thread): the module's, then the build's
    // flat output.
    type Cols<'s> = [(&'s [Op], &'s [u32]); 2];
    let srcs: Vec<Cols> = shards
        .iter()
        .map(|sh| {
            let m = &sh.m;
            [
                (&m.ops.as_slice()[..m.n_ops], &m.block_first_op.as_slice()[..m.n_blocks]),
                flat.map_or((&[][..], &[][..]), |f| (&f.ops[..], &f.blocks[..])),
            ]
        })
        .collect();
    std::thread::scope(|sc| {
        for ((((src, plan), ops), fns), bls) in srcs.iter().zip(plans).zip(ops).zip(fns).zip(bls) {
            sc.spawn(move || {
                let (ops0, fns0, bls0) = (plan.ops, plan.funcs, plan.blocks);
                for sg in &plan.segs {
                    let shift = |p: u32| p.wrapping_sub(sg.ops.0).wrapping_add(sg.new_op);
                    let d = (sg.new_op - ops0) as usize;
                    let src = src[sg.flat as usize];
                    for (k, s) in src.0[sg.ops.0 as usize..sg.ops.1 as usize].iter().enumerate() {
                        ops[d + k] = plan.op(sg, *s);
                    }
                    for blk in sg.blocks.0..sg.blocks.1 {
                        let mb = sg.new_block + (blk - sg.blocks.0);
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
}
