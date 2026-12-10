//! Merging the modules of parallel lowering shards (`worklist`, phase B). Every shard starts from a copy of the module
//! phase A built (the base) and only appends: functions, blocks, ops, rodata, data, imports, relocations,
//! thread-locals. The merged module is the base followed by each shard's appendix, in shard order, with every reference
//! into an appendix shifted: function and block ids, op positions, rodata and data offsets (appendices start at the same
//! offset modulo 4096 as in their shard, so alignments are kept), import ids (by name) and thread-local indices.
//!
//! A static first referenced in phase B may be referenced by several shards, each of which gave it room in its own
//! data appendix; it must exist once, so every shard's references to it go to the copy of the first shard that has it.
//! Generic instances two shards both lowered stay as two functions (each shard calls its own).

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

/// What a shard hands to the merge: its module and the statics it gave room to beyond the base, `(def, data offset,
/// size)`.
pub struct Appendix {
    pub m: ModuleBuf,
    pub statics: Vec<(u32, u32, u32)>,
}

/// Where a shard's appendix went in the merged module.
#[derive(Clone, Copy, Debug)]
pub struct Shift {
    pub base_funcs: u32,
    pub funcs: u32,
}

impl Shift {
    /// The merged id of the shard's function `f`.
    pub fn func(&self, f: u32) -> u32 {
        if f < self.base_funcs { f } else { self.funcs + (f - self.base_funcs) }
    }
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
        if (f as usize) < self.base.funcs { f } else { self.funcs + (f - self.base.funcs as u32) }
    }
    fn block(&self, b: u32) -> u32 {
        if (b as usize) < self.base.blocks { b } else { self.blocks + (b - self.base.blocks as u32) }
    }
    fn op_pos(&self, p: u32) -> u32 {
        if (p as usize) < self.base.ops { p } else { self.ops + (p - self.base.ops as u32) }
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

/// Appends every shard's appendix to `out` (which holds the base, with room for everything). Returns where each shard's
/// functions went. The byte images, imports and thread-locals are laid out first; then each shard's ops, function and
/// block starts are copied and rewritten on a thread of their own (their destinations do not overlap).
pub fn merge(out: &mut ModuleBuf, base: Base, shards: &[Appendix]) -> Result<Vec<Shift>, String> {
    let mut canon: HashMap<u32, u32> = HashMap::new();
    let mut plans = vec![];
    for sh in shards {
        let m = &sh.m;
        let (new_ops, new_funcs, new_blocks) = (m.n_ops - base.ops, m.n_funcs - base.funcs, m.n_blocks - base.blocks);
        if out.n_ops + new_ops > out.ops.len()
            || out.n_funcs + new_funcs > out.func_first_op.len()
            || out.n_blocks + new_blocks > out.block_first_op.len()
        {
            return Err("merged module capacity exceeded".into());
        }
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
        };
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
        out.n_ops += new_ops;
        out.n_funcs += new_funcs;
        out.n_blocks += new_blocks;
        out.bound_words += m.bound_words - base.bound_words;
        plans.push(plan);
    }
    // Ops, function and block starts: disjoint destinations, one thread per shard.
    let lens = |f: &dyn Fn(&ModuleBuf) -> usize| -> Vec<usize> { shards.iter().map(|s| f(&s.m)).collect() };
    let op_lens = lens(&|m| m.n_ops - base.ops);
    let fn_lens = lens(&|m| m.n_funcs - base.funcs);
    let bl_lens = lens(&|m| m.n_blocks - base.blocks);
    let (o0, f0, b0) = (plans.first().map_or(0, |p| p.ops as usize), base.funcs, base.blocks);
    let ops = split_mut(&mut out.ops.as_mut_slice()[o0..], &op_lens);
    let fns =
        split_mut(&mut out.func_first_op.as_mut_slice()[plans.first().map_or(f0, |p| p.funcs as usize)..], &fn_lens);
    let bls =
        split_mut(&mut out.block_first_op.as_mut_slice()[plans.first().map_or(b0, |p| p.blocks as usize)..], &bl_lens);
    // The shards' source columns, as plain slices (the Metal buffers stay on this thread).
    let srcs: Vec<(&[Op], &[u32], &[u32])> = shards
        .iter()
        .map(|sh| {
            let m = &sh.m;
            (
                &m.ops.as_slice()[base.ops..m.n_ops],
                &m.func_first_op.as_slice()[base.funcs..m.n_funcs],
                &m.block_first_op.as_slice()[base.blocks..m.n_blocks],
            )
        })
        .collect();
    std::thread::scope(|sc| {
        for ((((src, plan), ops), fns), bls) in srcs.iter().zip(&plans).zip(ops).zip(fns).zip(bls) {
            sc.spawn(move || {
                for (d, s) in ops.iter_mut().zip(src.0) {
                    *d = plan.op(*s);
                }
                for (d, &s) in fns.iter_mut().zip(src.1) {
                    *d = plan.op_pos(s);
                }
                for (d, &s) in bls.iter_mut().zip(src.2) {
                    *d = plan.op_pos(s);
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
    Ok(plans.iter().map(|p| Shift { base_funcs: base.funcs as u32, funcs: p.funcs }).collect())
}
