//! The global type and list interner: buffers, the encoding of one interning round, and host-side readers.
//!
//! See `FORMAT.md` ("Interner") for the entry layout and the determinism argument. A round takes a request array
//! (`n` positions, each a type entry or "none", or a list of elements in a scratch array) and returns one id per
//! position; ids depend only on the content and the positions, never on thread timing.

use crate::consts::{tf, tk};
use crate::fuel;
use crate::gpu::Launch;
use concorde_gpu::{CommandBatch, GpuBuffer, Len, MetalContext, safety, scan};
use std::sync::Mutex;

/// Mirrors `struct IParams` in `shaders/intern.metal`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct IParams {
    pub ty_mask: u32,
    pub ty_cap: u32,
    pub l_mask: u32,
    pub l_cap: u32,
    pub pool_cap: u32,
    pub pad: [u32; 3],
}

/// Capacities (type entries, pool words). An overflow is reported in `ctl[2]`; the caller repeats with more.
#[derive(Clone, Copy, Debug)]
pub struct Caps {
    pub types: usize,
    pub pool_words: usize,
}

impl Caps {
    /// From the arena size: std's header types and lists are about 12% and 70% of the node count (with margin).
    pub fn for_nodes(n: usize) -> Self {
        Caps { types: (n / 4).max(1 << 14), pool_words: (n * 2).max(1 << 16) }
    }

    pub fn doubled(self) -> Self {
        Caps { types: self.types * 2, pool_words: self.pool_words * 2 }
    }
}

pub struct Interner {
    pub params: IParams,
    /// `ents[id] = [kind, a, b, flags]`; id 0 is unused.
    pub ents: GpuBuffer<[u32; 4]>,
    /// Lists: the word before an id is the length; the empty list is id 1.
    pub pool: GpuBuffer<u32>,
    /// `[next type id, next pool word, status (1 type table full, 2 pool full, 4 probe overflow)]`.
    pub ctl: GpuBuffer<u32>,
    /// The fuel buffer of the run (`fuel.rs`), one region per command buffer: its pool, and the loops of every kernel
    /// of the run that loops (the interner's included) that ran out of fuel.
    pub fuel: GpuBuffer<u32>,
    /// The command buffers begun so far, and the caps of the looping dispatches of the current one.
    meter: Mutex<Meter>,
    ty_tab: GpuBuffer<u32>,
    ty_min: GpuBuffer<u32>,
    l_tab: GpuBuffer<u32>,
    l_min: GpuBuffer<u32>,
}

/// The command buffers of a run as they are encoded (`Interner::begin_buffer`).
#[derive(Debug, Default)]
struct Meter {
    /// Command buffers begun; the current one uses region `(buffers - 1) % fuel::REGIONS` of the fuel buffer.
    buffers: usize,
    /// Per-thread caps of the looping dispatches of the current one, and the shares of its groups (its pool).
    caps: Vec<u64>,
    shares: u64,
    /// The run's caps are the wide ones (`fuel::KERNELS`); the run's arena size (the shares scale with it).
    wide: bool,
    nodes: u64,
}

fn slots_for(cap: usize) -> usize {
    (cap * 2).next_power_of_two().max(1024)
}


/// Worst case in ms of a command buffer with `caps` plus `group`'s kernels and the pool of `shares + share`.
fn group_ms(caps: &[u64], shares: u64, wide: bool, nodes: u64, group: &fuel::Group) -> (f64, bool) {
    let mut latency: f64 = caps.iter().map(|&c| c as f64 * safety::BRANCHY_STEP_NS / 1e6).sum();
    for k in group.kernels {
        latency += fuel::cap(k, wide) as f64 * safety::BRANCHY_STEP_NS / 1e6;
    }
    let pool = (shares + group.share(nodes, wide)).min(fuel::POOL_MAX);
    let ms = latency + pool as f64 * safety::BRANCHY_DERATE / safety::STEPS_PER_US / 1e3;
    (ms, !caps.is_empty())
}

impl Interner {
    pub fn new(ctx: &MetalContext, caps: Caps) -> Result<Self, String> {
        Interner::new_in(&mut crate::reserve::TyAlloc::Fresh(ctx), caps)
    }

    pub(crate) fn new_in(al: &mut crate::reserve::TyAlloc<'_>, caps: Caps) -> Result<Self, String> {
        let (ts, ls) = (slots_for(caps.types), slots_for(caps.pool_words / 4));
        let params = IParams {
            ty_mask: ts as u32 - 1,
            ty_cap: caps.types as u32,
            l_mask: ls as u32 - 1,
            l_cap: (caps.pool_words / 4) as u32,
            pool_cap: caps.pool_words as u32,
            pad: [0; 3],
        };
        let fuel = al.buf::<u32>(crate::fuel::words())?;
        let mut ctl = al.buf::<u32>(8)?;
        if !al.is_plan() {
            ctl.as_mut_slice()[0] = 1;
            ctl.as_mut_slice()[1] = 1;
        }
        let pool = al.buf::<u32>(caps.pool_words)?;
        Ok(Interner {
            params,
            ents: al.buf(caps.types)?,
            pool,
            ctl,
            fuel,
            meter: Mutex::default(),
            ty_tab: al.buf(ts)?,
            ty_min: al.buf(ts)?,
            l_tab: al.buf(ls)?,
            l_min: al.buf(ls)?,
        })
    }

    /// Sets the run's mode: the wide caps and pools (`fuel.rs`) or not, and the arena size the shares scale with.
    pub fn set_run(&self, wide: bool, nodes: usize) {
        let mut m = self.meter();
        (m.wide, m.nodes) = (wide, nodes as u64);
    }

    /// Starts the fuel of command buffer `b` in the next region of the fuel buffer: the run's caps written into the
    /// region, one dispatch that fills its pool on the GPU (`ty_fuel_init`, with the value `end_buffer` writes; it stays
    /// empty when the buffer before it ran out). Every command buffer that runs a kernel of this crate that loops, the
    /// interning rounds included, begins with this, and is checked with `end_buffer` before it is committed.
    pub fn begin_buffer(&self, ctx: &MetalContext, b: &CommandBatch) {
        self.begin_buffer_pool(ctx, b, fuel::DEFAULT_POOL);
    }

    /// Begins a command buffer whose pool is known before its first kernel binds the fuel buffer. The WebGPU host
    /// bridge uploads a buffer mirror when a binding is first encoded, so `end_buffer`'s later write would be too late
    /// for `ty_fuel_init`; `Submit` plans the cuts and their pools and passes the pool here.
    pub(crate) fn begin_buffer_pool(&self, ctx: &MetalContext, b: &CommandBatch, pool: u64) {
        let mut m = self.meter();
        let k = m.buffers;
        m.buffers += 1;
        m.caps.clear();
        m.shares = 0;
        let at = k % fuel::REGIONS * fuel::REGION;
        // The region was last used `REGIONS` command buffers ago, long complete (concorde-gpu keeps at most 16 of the
        // process's command buffers in flight).
        let mut words = self.fuel.reinterpret::<u32>();
        for (i, kd) in fuel::KERNELS.iter().enumerate() {
            words.as_mut_slice()[at + fuel::W_CAPS + i] = if m.wide { kd.2 } else { kd.1 };
        }
        words.as_mut_slice()[at + fuel::W_POOLV] = pool.min(fuel::POOL_MAX) as u32;
        let prev = if k == 0 { u32::MAX } else { ((k - 1) % fuel::REGIONS * fuel::REGION) as u32 };
        b.bind_pipeline(ctx.pipeline("ty_fuel_init"));
        b.set_buffer(0, &self.fuel);
        b.set_bytes(1, &[at as u32, prev]);
        b.dispatch_threads(1, 1);
    }

    /// The worst case in ms of the command buffer being encoded with `group` added, and whether it has a looping
    /// dispatch yet (`Submit::fit`).
    pub fn with_group(&self, group: &fuel::Group) -> (f64, bool) {
        let m = self.meter();
        group_ms(&m.caps, m.shares, m.wide, m.nodes, group)
    }

    /// Plans the command-buffer cuts and pools for a sequence of groups whose kernels' cap lists are exactly each
    /// group's `kernels` (`Submit::plan`). Returns `(cut_before, pool)` per group, where `pool` is the pool of the
    /// buffer the group belongs to.
    pub(crate) fn plan_groups(&self, groups: &[&fuel::Group]) -> Vec<(bool, u64)> {
        let m = self.meter();
        let (nodes, wide) = (m.nodes, m.wide);
        let mut caps: Vec<u64> = Vec::new();
        let mut shares = 0u64;
        let mut cuts = vec![false; groups.len()];
        for (i, g) in groups.iter().enumerate() {
            let (ms, loops) = group_ms(&caps, shares, wide, nodes, g);
            if loops && ms > safety::TARGET_MS {
                cuts[i] = true;
                caps.clear();
                shares = 0;
            }
            shares = shares.saturating_add(g.share(nodes, wide));
            caps.extend(g.kernels.iter().map(|k| fuel::cap(k, wide) as u64));
        }
        let mut out = Vec::with_capacity(groups.len());
        let mut start = 0usize;
        while start < groups.len() {
            let mut end = start + 1;
            while end < groups.len() && !cuts[end] {
                end += 1;
            }
            let mut sum = 0u64;
            let mut buf_caps = Vec::new();
            for g in &groups[start..end] {
                sum = sum.saturating_add(g.share(nodes, wide));
                buf_caps.extend(g.kernels.iter().map(|k| fuel::cap(k, wide) as u64));
            }
            let pool = sum.min(fuel::room(&buf_caps)).max(1);
            for i in start..end {
                out.push((i != 0 && cuts[i], pool));
            }
            start = end;
        }
        out
    }

    /// Adds `group`'s share to the pool of the command buffer being encoded (`Submit::fit`).
    pub fn add_share(&self, group: &fuel::Group) {
        let mut m = self.meter();
        let s = group.share(m.nodes, m.wide);
        m.shares += s;
    }

    /// Binds the current command buffer's region of the fuel buffer at `fuel::BUF` for a dispatch of `kernel`, a kernel
    /// that loops (`fuel::KERNELS`), and counts its cap toward the command buffer's worst case.
    pub fn bind_fuel(&self, b: &CommandBatch, kernel: &str) {
        let mut m = self.meter();
        let c = fuel::cap(kernel, m.wide) as u64;
        m.caps.push(c);
        let region = m.buffers.saturating_sub(1) % fuel::REGIONS;
        b.set_buffer_offset(fuel::BUF, &self.fuel, region * fuel::REGION * 4);
    }

    /// The worst case in ms of the command buffer begun last (`fuel::buffer_ms` of its looping dispatches and its pool,
    /// the shares of its groups, which this writes into its region for `ty_fuel_init`); `Err` if it is over
    /// `safety::TARGET_MS` (GPU safety rule 2): the buffer must not be committed.
    pub fn end_buffer(&self) -> Result<f64, String> {
        self.end_buffer_check(None)
    }

    /// Like `end_buffer`, but verifies the pool matches the prewritten plan (and keeps the same `W_POOLV`).
    pub(crate) fn end_buffer_for(&self, expected: u64) -> Result<f64, String> {
        self.end_buffer_check(Some(expected))
    }

    fn end_buffer_check(&self, expected: Option<u64>) -> Result<f64, String> {
        let m = self.meter();
        let pool = m.shares.min(fuel::room(&m.caps)).max(1);
        if let Some(e) = expected
            && e != pool
        {
            return Err(format!(
                "concorde-ty: command buffer {} pool plan mismatch: planned {e}, actual {pool} ({} caps)",
                m.buffers.saturating_sub(1),
                m.caps.len()
            ));
        }
        let ms = fuel::buffer_ms(&m.caps, pool);
        if ms > safety::TARGET_MS {
            return Err(format!(
                "concorde-ty: command buffer {} could take {ms:.1} ms of GPU time ({} looping dispatches, caps \
                 {:?}, pool {pool}), over safety::TARGET_MS ({} ms): split it",
                m.buffers.saturating_sub(1),
                m.caps.len(),
                m.caps,
                safety::TARGET_MS
            ));
        }
        let at = m.buffers.saturating_sub(1) % fuel::REGIONS * fuel::REGION;
        self.fuel.reinterpret::<u32>().as_mut_slice()[at + fuel::W_POOLV] = pool as u32;
        Ok(ms)
    }

    fn meter(&self) -> std::sync::MutexGuard<'_, Meter> {
        self.meter.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Encodes the table initialisation and the interning of the preseeded types (ids `1..ty::N_PRESEEDED`).
    pub fn encode_init(&self, ctx: &MetalContext, batch: &CommandBatch) -> Result<(), String> {
        batch.bind_pipeline(ctx.pipeline("ty_tab_init"));
        batch.set_buffer(0, &self.ty_tab);
        batch.set_buffer(1, &self.ty_min);
        batch.set_buffer(2, &self.l_tab);
        batch.set_buffer(3, &self.l_min);
        batch.set_bytes(4, &self.params);
        batch.dispatch_threads_strided(self.ty_tab.len().max(self.l_tab.len()), 256);
        let seeds = crate::header::preseeded();
        assert!(seeds.len() <= 64);
        let mut seed_arr = [[0u32; 4]; 64];
        seed_arr[..seeds.len()].copy_from_slice(&seeds);
        batch.bind_pipeline(ctx.pipeline("ty_seed"));
        batch.set_bytes(0, &seed_arr);
        batch.set_buffer(1, &self.ty_tab);
        batch.set_buffer(2, &self.ents);
        batch.set_buffer(3, &self.ctl);
        batch.set_bytes(4, &self.params);
        batch.set_bytes(5, &(seeds.len() as u32));
        batch.dispatch_threads(1, 1);
        Ok(())
    }

    /// One round of type interning over request positions `0..n` (`n` may be a GPU count). `req[p]` is
    /// `[kind, a, b, flags]` (kind 0 = no request); `res[p]` receives the id (0 for no request).
    pub fn encode_types<'a>(
        &self,
        ctx: &MetalContext,
        batch: &CommandBatch,
        req: &GpuBuffer<[u32; 4]>,
        res: &GpuBuffer<u32>,
        n: impl Into<Len<'a>>,
    ) -> Result<(), String> {
        let n = n.into();
        if n.capacity() == 0 {
            return Ok(());
        }
        let launch = Launch::plan(ctx, batch, n)?;
        self.encode_types_with(ctx, batch, req, res, &launch)
    }

    /// Type interning reusing a caller-planned [`Launch`].
    pub(crate) fn encode_types_with(
        &self,
        ctx: &MetalContext,
        batch: &CommandBatch,
        req: &GpuBuffer<[u32; 4]>,
        res: &GpuBuffer<u32>,
        launch: &Launch<'_, '_>,
    ) -> Result<(), String> {
        self.encode_types_core(ctx, batch, req, launch, |rslot, total| {
            launch.run(ctx, batch, "ty_resolve", 3, |b| {
                b.set_buffer(0, rslot);
                b.set_buffer(1, &self.ty_tab);
                b.set_buffer(2, res);
                b.set_buffer(4, &self.ctl);
                b.set_buffer(5, total);
                b.set_bytes(6, &self.params);
            });
        })
    }

    /// Type interning with fused `ty_commit` + `ty_resolve` + `ty_finish` for lowering rounds.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_types_finish(
        &self,
        ctx: &MetalContext,
        batch: &CommandBatch,
        req: &GpuBuffer<[u32; 4]>,
        tmode: &GpuBuffer<u32>,
        lres: &GpuBuffer<u32>,
        out: &GpuBuffer<u32>,
        active: &GpuBuffer<u32>,
        still: &GpuBuffer<u32>,
        launch: &Launch<'_, '_>,
    ) -> Result<(), String> {
        self.encode_types_core(ctx, batch, req, launch, |rslot, total| {
            launch.run(ctx, batch, "ty_resolve_finish", 11, |b| {
                b.set_buffer(0, rslot);
                b.set_buffer(1, &self.ty_tab);
                b.set_buffer(2, tmode);
                b.set_buffer(3, lres);
                b.set_buffer(4, out);
                b.set_buffer(5, req);
                b.set_buffer(6, active);
                b.set_buffer(7, still);
                b.set_buffer(8, &self.ctl);
                b.set_buffer(9, total);
                b.set_bytes(10, &self.params);
            });
        })
    }

    fn encode_flag_scan(
        ctx: &MetalContext,
        batch: &CommandBatch,
        launch: &Launch<'_, '_>,
        vals: &GpuBuffer<u32>,
        offs: &GpuBuffer<u32>,
        total: &GpuBuffer<u32>,
        fast_kernel: &str,
        fast_n_slot: usize,
        slow_kernel: &str,
        slow_n_slot: usize,
        bind_prefix: impl Fn(&CommandBatch) -> usize,
    ) -> Result<(), String> {
        if launch.can_fast_scan() {
            let nb = launch.n.capacity().div_ceil(crate::gpu::BLOCK_ITEMS).max(1);
            let block_sums = ctx.scratch::<u32>(batch, nb)?;
            launch.run_blocks(ctx, batch, fast_kernel, fast_n_slot, |b| {
                let k = bind_prefix(b);
                b.set_buffer(k, vals);
                b.set_buffer(k + 1, offs);
                b.set_buffer(k + 2, &block_sums);
                b.set_buffer(k + 3, total);
            });
            launch.finish_fused_scan(ctx, batch, offs, &block_sums, total);
        } else {
            launch.run(ctx, batch, slow_kernel, slow_n_slot, |b| {
                let k = bind_prefix(b);
                b.set_buffer(k, vals);
            });
            scan::encode_scan_u32_total(ctx, batch, vals, offs, total, launch.n)?;
        }
        Ok(())
    }

    fn encode_types_core(
        &self,
        ctx: &MetalContext,
        batch: &CommandBatch,
        req: &GpuBuffer<[u32; 4]>,
        launch: &Launch<'_, '_>,
        resolve: impl FnOnce(&GpuBuffer<u32>, &GpuBuffer<u32>),
    ) -> Result<(), String> {
        let cap = launch.n.capacity();
        if cap == 0 {
            return Ok(());
        }
        let (rslot, flags, offs, total) = (
            ctx.scratch::<u32>(batch, cap)?,
            ctx.scratch::<u32>(batch, cap)?,
            ctx.scratch::<u32>(batch, cap)?,
            ctx.scratch::<u32>(batch, 1)?,
        );
        launch.run(ctx, batch, "ty_insert", 7, |b| {
            b.set_buffer(0, req);
            b.set_buffer(1, &rslot);
            b.set_buffer(2, &self.ty_tab);
            b.set_buffer(3, &self.ty_min);
            b.set_buffer(4, &self.ents);
            b.set_bytes(5, &self.params);
            b.set_buffer(6, &self.ctl);
            self.bind_fuel(b, "ty_insert");
        });
        Self::encode_flag_scan(ctx, batch, launch, &flags, &offs, &total, "ty_flag_scan", 7, "ty_flag", 4, |b| {
            b.set_buffer(0, &rslot);
            b.set_buffer(1, &self.ty_tab);
            b.set_buffer(2, &self.ty_min);
            3
        })?;
        launch.run(ctx, batch, "ty_assign", 8, |b| {
            b.set_buffer(0, req);
            b.set_buffer(1, &rslot);
            b.set_buffer(2, &flags);
            b.set_buffer(3, &offs);
            b.set_buffer(4, &self.ty_tab);
            b.set_buffer(5, &self.ents);
            b.set_buffer(6, &self.ctl);
            b.set_bytes(7, &self.params);
        });
        drop((flags, offs));
        resolve(&rslot, &total);
        Ok(())
    }

    /// One round of list interning over request positions `0..n`. `lreq[p] = [offset into lsc, length]`: length
    /// `u32::MAX` means no request (result 0), 0 the empty list (result 1). `res[p]` receives the list id.
    pub fn encode_lists<'a>(
        &self,
        ctx: &MetalContext,
        batch: &CommandBatch,
        lsc: &GpuBuffer<u32>,
        lreq: &GpuBuffer<[u32; 2]>,
        res: &GpuBuffer<u32>,
        n: impl Into<Len<'a>>,
    ) -> Result<(), String> {
        let n = n.into();
        if n.capacity() == 0 {
            return Ok(());
        }
        let launch = Launch::plan(ctx, batch, n)?;
        self.encode_lists_with(ctx, batch, lsc, lreq, res, &launch)
    }

    /// List interning reusing a caller-planned [`Launch`].
    pub(crate) fn encode_lists_with(
        &self,
        ctx: &MetalContext,
        batch: &CommandBatch,
        lsc: &GpuBuffer<u32>,
        lreq: &GpuBuffer<[u32; 2]>,
        res: &GpuBuffer<u32>,
        launch: &Launch<'_, '_>,
    ) -> Result<(), String> {
        self.encode_lists_core(ctx, batch, lsc, lreq, launch, |rslot, total| {
            launch.run(ctx, batch, "ls_resolve", 4, |b| {
                b.set_buffer(0, lreq);
                b.set_buffer(1, rslot);
                b.set_buffer(2, &self.l_tab);
                b.set_buffer(3, res);
                b.set_buffer(5, &self.ctl);
                b.set_buffer(6, total);
                b.set_bytes(7, &self.params);
            });
        })
    }

    /// List interning with fused `ls_commit` + `ls_resolve` + `ty_step_b` for lowering rounds.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_lists_step_b(
        &self,
        ctx: &MetalContext,
        batch: &CommandBatch,
        lsc: &GpuBuffer<u32>,
        lreq: &GpuBuffer<[u32; 2]>,
        res: &GpuBuffer<u32>,
        tmode: &GpuBuffer<u32>,
        treq: &GpuBuffer<[u32; 4]>,
        launch: &Launch<'_, '_>,
    ) -> Result<(), String> {
        self.encode_lists_core(ctx, batch, lsc, lreq, launch, |rslot, total| {
            launch.run(ctx, batch, "ls_resolve_step_b", 9, |b| {
                b.set_buffer(0, lreq);
                b.set_buffer(1, rslot);
                b.set_buffer(2, &self.l_tab);
                b.set_buffer(3, res);
                b.set_buffer(4, tmode);
                b.set_buffer(5, treq);
                b.set_buffer(6, &self.ctl);
                b.set_buffer(7, total);
                b.set_bytes(8, &self.params);
            });
        })
    }

    fn encode_lists_core(
        &self,
        ctx: &MetalContext,
        batch: &CommandBatch,
        lsc: &GpuBuffer<u32>,
        lreq: &GpuBuffer<[u32; 2]>,
        launch: &Launch<'_, '_>,
        resolve: impl FnOnce(&GpuBuffer<u32>, &GpuBuffer<u32>),
    ) -> Result<(), String> {
        let cap = launch.n.capacity();
        if cap == 0 {
            return Ok(());
        }
        let (rslot, size, offs, total) = (
            ctx.scratch::<u32>(batch, cap)?,
            ctx.scratch::<u32>(batch, cap)?,
            ctx.scratch::<u32>(batch, cap)?,
            ctx.scratch::<u32>(batch, 1)?,
        );
        launch.run(ctx, batch, "ls_insert", 8, |b| {
            b.set_buffer(0, lsc);
            b.set_buffer(1, lreq);
            b.set_buffer(2, &rslot);
            b.set_buffer(3, &self.l_tab);
            b.set_buffer(4, &self.l_min);
            b.set_buffer(5, &self.pool);
            b.set_bytes(6, &self.params);
            b.set_buffer(7, &self.ctl);
            self.bind_fuel(b, "ls_insert");
        });
        Self::encode_flag_scan(ctx, batch, launch, &size, &offs, &total, "ls_flag_scan", 8, "ls_flag", 5, |b| {
            b.set_buffer(0, lreq);
            b.set_buffer(1, &rslot);
            b.set_buffer(2, &self.l_tab);
            b.set_buffer(3, &self.l_min);
            4
        })?;
        launch.run(ctx, batch, "ls_assign", 9, |b| {
            b.set_buffer(0, lsc);
            b.set_buffer(1, lreq);
            b.set_buffer(2, &rslot);
            b.set_buffer(3, &size);
            b.set_buffer(4, &offs);
            b.set_buffer(5, &self.l_tab);
            b.set_buffer(6, &self.pool);
            b.set_buffer(7, &self.ctl);
            b.set_bytes(8, &self.params);
            self.bind_fuel(b, "ls_assign");
        });
        drop((size, offs));
        resolve(&rslot, &total);
        Ok(())
    }

    /// Status bits after the batch completed: 1 type table full, 2 list pool full, 4 probe overflow.
    pub fn status(&self) -> u32 {
        self.ctl.as_slice()[2]
    }

    pub fn n_types(&self) -> usize {
        self.ctl.as_slice()[0] as usize
    }

    pub fn pool_words(&self) -> usize {
        self.ctl.as_slice()[1] as usize
    }

    /// Host view for printing and tests (valid after the producing batch completed).
    pub fn view(&self) -> TyView<'_> {
        TyView { ents: self.ents.as_slice(), pool: self.pool.as_slice(), n_types: self.n_types() }
    }
}

/// A decoded type entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TyEntry {
    pub kind: u32,
    pub a: u32,
    pub b: u32,
    pub flags: u32,
}

/// Read-only host view of the interned tables.
#[derive(Clone, Copy)]
pub struct TyView<'a> {
    pub ents: &'a [[u32; 4]],
    pub pool: &'a [u32],
    pub n_types: usize,
}

impl<'a> TyView<'a> {
    pub fn ty(&self, id: u32) -> TyEntry {
        let e = self.ents[id as usize];
        TyEntry { kind: e[0], a: e[1], b: e[2], flags: e[3] }
    }

    pub fn list(&self, id: u32) -> &'a [u32] {
        let len = self.pool[id as usize - 1] as usize;
        &self.pool[id as usize..id as usize + len]
    }
}

/// Read-only view of either a contiguous GPU [`TyView`] or a segmented [`crate::solve_cpu::Tcx`] (`base` + `own`).
#[derive(Clone, Copy)]
pub struct TcxView<'a> {
    pub base_ents: &'a [[u32; 4]],
    pub own_ents: &'a [[u32; 4]],
    pub base_pool: &'a [u32],
    pub own_pool: &'a [u32],
    pub n_types: usize,
}

impl<'a> From<TyView<'a>> for TcxView<'a> {
    #[inline]
    fn from(v: TyView<'a>) -> Self {
        TcxView { base_ents: v.ents, own_ents: &[], base_pool: v.pool, own_pool: &[], n_types: v.n_types }
    }
}

impl<'a> TcxView<'a> {
    #[inline]
    pub fn ty(&self, id: u32) -> TyEntry {
        let i = id as usize;
        let bl = self.base_ents.len();
        let e = if i < bl { self.base_ents[i] } else { self.own_ents[i - bl] };
        TyEntry { kind: e[0], a: e[1], b: e[2], flags: e[3] }
    }

    #[inline]
    pub fn list(&self, id: u32) -> &'a [u32] {
        let i = id as usize;
        let bl = self.base_pool.len();
        if i <= bl {
            let len = self.base_pool[i - 1] as usize;
            &self.base_pool[i..i + len]
        } else {
            let o = i - bl;
            let len = self.own_pool[o - 1] as usize;
            &self.own_pool[o..o + len]
        }
    }
}

/// Kind-specific own flags (host-side mirror of the shader's `own_flags`), for tests.
pub fn own_flags(kind: u32) -> u32 {
    match kind {
        tk::PARAM => tf::HAS_PARAM,
        tk::ALIAS_PROJ => tf::HAS_PROJ,
        tk::ERROR => tf::HAS_ERROR,
        tk::INFER => tf::HAS_INFER,
        tk::ALIAS_OPAQUE => tf::HAS_OPAQUE,
        tk::ALIAS_FREE => tf::HAS_FREE_ALIAS,
        _ => 0,
    }
}
