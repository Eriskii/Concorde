//! The CPU version's tables in a `Resolved`, written by the host into buffers nothing is submitted with: the body
//! resolver's twin (`crate::twin`) and the step meters of the header kernels (`twin::steps`) then run without the GPU
//! having touched the input (GPU safety: measuring what the kernels' fuel must allow before they run). The layouts are
//! the kernels' (`FORMAT.md`), and `tests/cpu_vs_gpu.rs` checks that the values are theirs.

use super::CpuResult;
use crate::consts::{NONE, slot, st};
use crate::input::ResolveInput;
use crate::tables::{Limits, Resolved};
use concorde_gpu::MetalContext;

impl CpuResult {
    /// A `Resolved` holding these tables (defs, containers, name table, globs, imports, header paths). Allocates on
    /// `ctx` and submits nothing.
    pub fn to_resolved(&self, ctx: &MetalContext, input: &ResolveInput) -> Result<Resolved, String> {
        let t = &self.t;
        let mut lim = Limits::for_nodes(input.arena.head.len());
        let need = |have: usize, want: usize| want.max(have);
        lim.defs = need(lim.defs, t.defs.len());
        lim.conts = need(lim.conts, t.conts.len());
        lim.entries = need(lim.entries, t.ekey.len());
        lim.imports = need(lim.imports, t.imports.len());
        lim.paths = need(lim.paths, self.paths.len());
        let mut r = Resolved::alloc_from(ctx, input, lim, None)?;
        r.params.sym_bits = t.sym_bits;
        let nd = t.defs.len();
        for (d, x) in t.defs.iter().enumerate() {
            r.d0.as_mut_slice()[d] = [x.node, x.kind | x.attrs << 8, x.name, x.parent];
            r.d1.as_mut_slice()[d] = [x.module, x.cidx, x.krate, 0];
            r.dvis.as_mut_slice()[d] = x.vis;
            r.dnode.as_mut_slice()[d] = x.node;
        }
        for (c, &d) in t.conts.iter().enumerate() {
            r.cinfo.as_mut_slice()[c] = [d, t.cont_module[c], t.cont_kind[c], t.cont_crate[c]];
            r.cont_def.as_mut_slice()[c] = d;
            r.seg.as_mut_slice()[c] = [t.seg[c].0, t.seg[c].1];
            r.gseg.as_mut_slice()[c] = [t.gseg[c].0, t.gseg[c].1];
        }
        r.croot.as_mut_slice()[..t.n_crates].copy_from_slice(&t.croot);
        r.croot_def.as_mut_slice()[..t.n_crates].copy_from_slice(&t.croot_def);
        r.cprelude.as_mut_slice()[..t.n_crates].copy_from_slice(&t.cprelude);
        let ne = t.ekey.len();
        r.ekey.as_mut_slice()[..ne].copy_from_slice(&t.ekey);
        r.eval.as_mut_slice()[..ne].copy_from_slice(&t.eval);
        r.evis.as_mut_slice()[..ne].copy_from_slice(&t.evis);
        r.epos.as_mut_slice()[..ne].copy_from_slice(&t.epos);
        for (g, &(c, vis, ik)) in t.glob0.iter().enumerate() {
            r.glob0.as_mut_slice()[g] = [c, vis, ik, 0];
        }
        r.gtarget.as_mut_slice()[..t.gtarget.len()].copy_from_slice(&t.gtarget);
        let mut segw = Vec::new();
        for (ik, im) in t.imports.iter().enumerate() {
            r.imp0.as_mut_slice()[ik] = [im.flags, im.module, im.vis, im.name];
            r.imp1.as_mut_slice()[ik] = [segw.len() as u32, im.segs.len() as u32, im.ebase, im.krate];
            r.imp2.as_mut_slice()[ik] = [im.leaf, NONE, 0, 0];
            r.gp_of_imp.as_mut_slice()[ik] = im.gp;
            r.istate.as_mut_slice()[ik] = 1;
            segw.extend_from_slice(&im.segs);
        }
        if segw.len() > r.segw.len() {
            return Err(format!("{} segment words for {} slots", segw.len(), r.segw.len()));
        }
        r.segw.as_mut_slice()[..segw.len()].copy_from_slice(&segw);
        let cap = r.params.dyn_cap as usize;
        for (i, &(k, name, target)) in t.dyn_ext.iter().take(cap).enumerate() {
            r.dyn_ext.as_mut_slice()[i] = [k, name, target, 0];
        }
        r.status.as_mut_slice()[st::DYN_EXT] = t.dyn_ext.len() as u32;
        if t.dyn_ext.len() > cap {
            r.status.as_mut_slice()[st::OVERFLOW] |= 32;
        }
        for (p, &(node, res, flags)) in self.paths.iter().enumerate() {
            r.pnode.as_mut_slice()[p] = node;
            r.pres.as_mut_slice()[p] = res;
            r.pflags.as_mut_slice()[p] = flags;
        }
        let c = r.counts.as_mut_slice();
        c[slot::DEFS] = nd as u32;
        c[slot::CONTS] = t.conts.len() as u32;
        c[slot::ENTRIES] = ne as u32;
        c[slot::IMPORTS] = t.imports.len() as u32;
        c[slot::IMP_REAL] = (t.imports.len() - t.n_crates) as u32;
        c[slot::GLOBS] = t.glob0.len() as u32;
        c[slot::PATHS] = self.paths.len() as u32;
        Ok(r)
    }
}
