//! Solver preparation: the per-def tables, the sorted impl and assoc item entries (one command buffer).

use crate::gpu::{Launch, TG};
use crate::input::TyInput;
use crate::tables::Lowered;
use concorde_gpu::{CommandBatch, GpuBuffer, Len, MetalContext, compact, radix};

/// Tables the solver kernels read besides the interner, the impl records and the predicate rows.
pub struct Tables {
    pub ndefs: usize,
    /// The resolver's def table `(node, kind | attrs << 8, name, parent)` (shared with `Resolved`).
    pub d0: GpuBuffer<[u32; 4]>,
    /// `dx[def] = (type_of, lang kind, first predicate row in `psort`, row count)`.
    pub dx: GpuBuffer<[u32; 4]>,
    /// `dy[def] = (generics total, own generics, flags `consts::dyf`, parent def)`.
    pub dy: GpuBuffer<[u32; 4]>,
    /// Sorted trait impls `(trait, simplified self type, impl record, 0)`.
    pub tent: GpuBuffer<[u32; 4]>,
    pub n_tent: usize,
    /// Per trait def `(first, first blanket, end, special)` in `tent`.
    pub tseg: GpuBuffer<[u32; 4]>,
    /// Sorted assoc items `(parent def, ns << 31 | name, def, 0)`.
    pub aent: GpuBuffer<[u32; 4]>,
    pub n_aent: usize,
    /// Predicate rows sorted by owner def.
    pub psort: GpuBuffer<u32>,
}

fn thr(ctx: &MetalContext, b: &CommandBatch, kernel: &str, n: usize, bind: impl FnOnce(&CommandBatch)) {
    b.bind_pipeline(ctx.pipeline(kernel));
    bind(b);
    b.dispatch_threads(n, TG);
}

impl Tables {
    pub fn build(ctx: &MetalContext, input: &TyInput, l: &Lowered) -> Result<Tables, String> {
        let r = input.res;
        let a = input.arena;
        let ndefs = r.n(concorde_resolve::consts::slot::DEFS);
        let n = l.n_nodes;
        let ix = &l.index;
        let dx = ctx.alloc_zeroed::<[u32; 4]>(ndefs.max(1))?;
        let dy = ctx.alloc_zeroed::<[u32; 4]>(ndefs.max(1))?;
        let tseg = ctx.alloc_zeroed::<[u32; 4]>(ndefs + 1)?;
        let tent = ctx.alloc_zeroed::<[u32; 4]>(ix.cap)?;
        let aent = ctx.alloc_zeroed::<[u32; 4]>(ndefs.max(1))?;
        let psort = ctx.alloc_zeroed::<u32>(l.lim.nr.max(1))?;
        let n_assoc = ctx.alloc_zeroed::<u32>(1)?;
        let b = ctx.begin_batch()?;
        let nd = ndefs as u32;
        {
        thr(ctx, &b, "sv_defs", ndefs, |bb| {
            bb.set_buffer(0, &r.d0);
            bb.set_buffer(1, a.head);
            bb.set_buffer(2, a.size);
            bb.set_buffer(3, &l.ginfo);
            bb.set_buffer(4, &l.wpos);
            bb.set_buffer(5, &l.out);
            bb.set_buffer(6, &l.abits);
            bb.set_buffer(7, &dx);
            bb.set_buffer(8, &dy);
            bb.set_bytes(9, &nd);
        });
        let ni = Len::device(&ix.n_impls, ix.cap);
        let il = Launch::plan(ctx, &b, ni)?;
        il.run(ctx, &b, "sv_impl_ty", 2, |bb| {
            bb.set_buffer(0, &ix.irec0);
            bb.set_buffer(1, &dx);
        });
        let tk = input.tokens;
        thr(ctx, &b, "sv_lang", n, |bb| {
            bb.set_buffer(0, &l.lang_tok);
            bb.set_buffer(1, tk.lo);
            bb.set_buffer(2, tk.hi);
            bb.set_buffer(3, tk.src);
            bb.set_buffer(4, &l.dof);
            bb.set_buffer(5, &dx);
            bb.set_bytes(6, &(n as u32));
        });
        // Assoc items.
        let aflag = ctx.scratch::<u32>(&b, ndefs.max(1))?;
        thr(ctx, &b, "sv_aflag", ndefs, |bb| {
            bb.set_buffer(0, &r.d0);
            bb.set_buffer(1, &aflag);
            bb.set_bytes(2, &nd);
        });
        let alist = ctx.scratch::<u32>(&b, ndefs.max(1))?;
        compact::encode_select_indices(ctx, &b, &aflag, &alist, &n_assoc, ndefs)?;
        let akeys = ctx.scratch::<u64>(&b, ndefs.max(1))?;
        let avals = ctx.scratch::<u32>(&b, ndefs.max(1))?;
        let na = Len::device(&n_assoc, ndefs.max(1));
        let al = Launch::plan(ctx, &b, na)?;
        al.run(ctx, &b, "sv_akeys", 4, |bb| {
            bb.set_buffer(0, &alist);
            bb.set_buffer(1, &r.d0);
            bb.set_buffer(2, &akeys);
            bb.set_buffer(3, &avals);
        });
        radix::encode_radix_sort_u64(ctx, &b, &akeys, &avals, na, 64)?;
        al.run(ctx, &b, "sv_aent", 3, |bb| {
            bb.set_buffer(0, &akeys);
            bb.set_buffer(1, &avals);
            bb.set_buffer(2, &aent);
        });
        // Predicate rows sorted by owner def.
        let rows = Len::device(&l.crows, l.lim.nr);
        let rl = Launch::plan(ctx, &b, rows)?;
        let pkeys = ctx.scratch::<u32>(&b, l.lim.nr.max(1))?;
        rl.run(ctx, &b, "sv_pkeys", 4, |bb| {
            bb.set_buffer(0, &l.prow0);
            bb.set_buffer(1, &l.dof);
            bb.set_buffer(2, &pkeys);
            bb.set_buffer(3, &psort);
        });
        radix::encode_radix_sort_u32(ctx, &b, &pkeys, &psort, rows, 32)?;
        rl.run(ctx, &b, "sv_pbound", 2, |bb| {
            bb.set_buffer(0, &pkeys);
            bb.set_buffer(1, &dx);
        });
        thr(ctx, &b, "sv_pfix", ndefs, |bb| {
            bb.set_buffer(0, &dx);
            bb.set_bytes(1, &nd);
        });
        // Impl entries.
        let nt = Len::device(&ix.n_trait, ix.cap);
        let tl = Launch::plan(ctx, &b, nt)?;
        tl.run(ctx, &b, "sv_tent", 3, |bb| {
            bb.set_buffer(0, &ix.tkeys);
            bb.set_buffer(1, &ix.tvals);
            bb.set_buffer(2, &tent);
        });
        thr(ctx, &b, "sv_tseg", ndefs + 1, |bb| {
            bb.set_buffer(0, &ix.trait_lo);
            bb.set_buffer(1, &ix.trait_bl);
            bb.set_buffer(2, &ix.trait_hi);
            bb.set_buffer(3, &ix.trait_special);
            bb.set_buffer(4, &tseg);
            bb.set_bytes(5, &(ndefs as u32 + 1));
        });
        }
        b.commit_and_wait()?;
        let n_aent = n_assoc.as_slice()[0] as usize;
        let n_tent = ix.n_trait.as_slice()[0] as usize;
        Ok(Tables { ndefs, d0: r.d0.reinterpret(), dx, dy, tent, n_tent, tseg, aent, n_aent, psort })
    }
}
