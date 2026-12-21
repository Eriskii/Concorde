//! The body resolver's passes committed without waiting, for `concorde-front`'s chain of command buffers (resolve, the
//! header pass, collect, then every body's paths; `concorde-front/src/chain.rs`): `body_heads_begin` is the header
//! pass as a chain of command buffers (one on the std graph) that reads the resolver's counts on the GPU,
//! `body_count_begin` and `body_paths_begin` split `resolve_bodies` into its counting pass, which reads the arena only
//! and can run beside the resolver, and its paths pass. Each returns a handle to `finish` (wait and check, as the
//! synchronous versions do, with the CPU twin for a pass that runs out of fuel) or `abandon`.

use crate::bodies::{BodyCount, BodyRes, MERGE_STEPS, PATHS_MARGIN, PathsBegun, body_share, count_bufs, encode_count};
use crate::consts::{cap, pool, slot, st};
use crate::gpu::Gpu;
use crate::input::{ArenaView, Hygiene};
use crate::submit::At;
use crate::tables::Resolved;
use concorde_gpu::{GpuBuffer, MetalContext};
use std::time::Instant;

/// The single-word copy kernel: the Metal build uses the shared `concorde-gpu` kernel (its host offset lands on the
/// Metal buffer binding); the WebGPU port's static `ops_copy_u32` has no offset table, so unaligned word copies use
/// the resolver's own offset-table kernel (registered only there).
#[cfg(target_vendor = "apple")]
const COPY_U32: &str = "ops_copy_u32";
#[cfg(not(target_vendor = "apple"))]
const COPY_U32: &str = "res_copy_u32";

impl Resolved {
    /// The header pass (`resolve_body_heads`) as a chain of command buffers (`crate::gpu::Gpu`; one on the std graph),
    /// for a caller that commits it right behind `resolve_headers_begin` without waiting (`concorde-front`): count,
    /// scan, paths (in parts if their share needs them) and merge, with room for `cap` records, the def count copied
    /// from the resolver's counts into the parameters on the GPU, and the merge sized by the scanned record count. The
    /// paths' pool is armed from the counting pass's (they do not run on counts that ran out). `cap` must bound the
    /// records: each is a `TY_PATH` or `TRAIT_BOUND` node inside one of the leaves with bit 0 of `flags` clear
    /// (`concorde-front`'s `Merged::head_cap` counts them). `HeadsBegun::finish` waits and checks; the records, status
    /// words and merge are `resolve_body_heads`'s.
    pub fn body_heads_begin(
        &self,
        ctx: &MetalContext,
        arena: &ArenaView,
        hyg: Option<Hygiene>,
        flags: &GpuBuffer<u32>,
        bodies: &[u32],
        cap: usize,
    ) -> Result<HeadsBegun, String> {
        let t0 = Instant::now();
        let nb = bodies.len();
        if nb == 0 {
            return Ok(HeadsBegun { paths: None, bodies: vec![], t0, count_ok: true });
        }
        let bout = ctx.alloc_buffer::<[u32; 4]>(cap + nb)?;
        let params = self.body_params(hyg, nb, cap);
        let (bufs, k, value) = count_bufs(ctx, arena, bodies, Some(flags), self.limits.pool_max)?;
        // The status words the lookups read (`st::DYN_EXT`) are the resolver's, which its command buffers are still
        // writing: copied on the GPU, after them (a host copy now could hold some of their writes and not others).
        // The pool words (from `st::POOL0`) are this pass's own.
        let stat = ctx.alloc_zeroed::<u32>(st::WORDS)?;
        let g = Gpu::over(ctx, self, stat.reinterpret::<u32>(), bufs.nodes)?;
        concorde_gpu::ops::encode_copy_u32(ctx, &g.batch(), &self.status, &stat, st::POOL0)?;
        for j in 0..k {
            g.need("res_head_count", bufs.cap, 0, Some((At::Count, value)))?;
            encode_count(ctx, &g.batch(), arena, &bufs, Some(flags), j, k)?;
        }
        // The paths run only if the counting pass did not run out. Flush and wait for the counting pass first: on the
        // WebGPU bridge its host mirrors have to be current before they are read or re-uploaded by the next buffer.
        g.flush()?;
        let count_alive = bufs.cstat.as_slice()[1] != 0;
        // `Params::n_defs`: the resolver's def count, known on the GPU only; one copy of the parameters per part.
        // `pool::HEAD_PATHS` is calibrated against `std` (sparse body-local items); proc-macro crates (`serde_derive`,
        // `bevy`, `mlua`) can have denser header paths per arena node, so floor the share by `cap * 256` (~6.8x std's
        // 37.7 steps/record) without over-splitting large crates like `rustc-main` into dozens of serial GPU parts.
        let share = (body_share(pool::HEAD_PATHS, bufs.nodes) * PATHS_MARGIN / pool::MARGIN)
            .max((cap as u64).saturating_mul(256));
        let parts = Gpu::parts_for(cap::HEAD_PATHS, share);
        let mut pbufs = Vec::with_capacity(parts as usize);
        for _ in 0..parts {
            pbufs.push(ctx.upload_slice(std::slice::from_ref(&params))?);
        }
        if count_alive {
            g.threads_parts("res_head_paths", nb, 32, cap::HEAD_PATHS, share, |b, part, _| {
                let pb = &pbufs[part as usize];
                {
                    let mut p = pb.reinterpret::<crate::tables::Params>();
                    let p = &mut p.as_mut_slice()[0];
                    (p.pool, p.part, p.parts) = (g.pool_word() as u32, part, parts);
                }
                b.bind_pipeline(ctx.pipeline(COPY_U32));
                b.set_buffer_offset(0, &self.counts, slot::DEFS * 4);
                b.set_buffer_offset(1, pb, std::mem::offset_of!(crate::tables::Params, n_defs));
                b.set_bytes(2, &1u32);
                b.dispatch_threads(1, 1);
                b.bind_pipeline(ctx.pipeline("res_head_paths"));
                self.bind_paths(b, hyg, &stat, arena, &bufs, &bout);
                b.set_buffer(28, pb);
                b.set_buffer(29, flags);
            })?;
        }
        // The merge, over the scanned record count at `counts[nb]`: copy into a 1-word buffer so `constant uint& total`
        // at buffer 6 is bound at offset 0 (256-byte aligned for `MTLGPUFamilyMac2`).
        let n_rec = ctx.alloc_zeroed::<u32>(1)?;
        {
            let b = g.batch();
            b.bind_pipeline(ctx.pipeline(COPY_U32));
            b.set_buffer_offset(0, &bufs.counts, nb * 4);
            b.set_buffer(1, &n_rec);
            b.set_bytes(2, &1u32);
            b.dispatch_threads(1, 1);
        }
        let merge_n = cap.max(1);
        let mut parts = 1u32;
        let per = loop {
            let per = merge_n.div_ceil(parts as usize).max(1);
            let need = Gpu::parts_for(cap::MERGE, (per as u64).saturating_mul(MERGE_STEPS));
            if need <= parts {
                break per;
            }
            parts = need;
        };
        let part_share = (per as u64).saturating_mul(MERGE_STEPS);
        for part in 0..parts {
            let base = part as usize * per;
            if base >= merge_n {
                break;
            }
            let len = (merge_n - base).min(per);
            g.threads_tg("res_body_merge", len, 64, cap::MERGE, part_share, |b| {
                self.bind_merge(ctx, b, arena, &bout, (&stat, g.pool_word()));
                b.set_buffer(6, &n_rec);
                b.set_bytes(8, &(base as u32));
            })?;
        }
        let sent = g.finish()?.into_iter().map(|s| (s, stat.reinterpret::<u32>())).collect();
        let paths = PathsBegun { nb, out_cap: cap, bufs, bout, gpu_ms: vec![], fuel: vec![], sent };
        Ok(HeadsBegun { paths: Some(paths), bodies: bodies.to_vec(), t0, count_ok: count_alive })
    }

    /// Every body's paths (`resolve_bodies` without the merge), for a caller that waits later (`BodiesBegun::finish`):
    /// waits for the counting pass `body_count_begin` committed (earlier, so it ran beside other work) and commits the
    /// paths pass. The resolver's tables must be final (`ResolveBegun::finish`).
    ///
    /// With `after` (a buffer that work committed before writes last, such as collect's status words,
    /// `LowerBegun::status`), the pass starts after that work. Metal runs two command buffers of a queue at once when
    /// neither may write a buffer the other binds (`concorde-gpu/examples/queues.rs`), and beside collect this pass
    /// slowed collect down to about its own length (both 19 ms instead of 8.5 and 15 after each other), while the
    /// stages after the front wait for collect first.
    pub fn body_paths_begin(
        &self,
        ctx: &MetalContext,
        arena: &ArenaView,
        hyg: Option<Hygiene>,
        count: BodyCount,
        after: Option<&GpuBuffer<u32>>,
    ) -> Result<BodiesBegun, String> {
        let t0 = Instant::now();
        let paths = self.paths_begin(ctx, arena, hyg, count, None, after);
        Ok(BodiesBegun { paths, t0, split: None, ready: None })
    }

    /// Resolves all `bodies` on the CPU twin (byte-identical to the GPU pass) on `threads` threads, returning a
    /// ready [`BodiesBegun`] so callers waiting later (`World::body_paths`) pay `0.0 ms`.
    pub fn body_paths_cpu(
        &self,
        arena: &ArenaView,
        hyg: Option<Hygiene>,
        bodies: &[u32],
        threads: usize,
    ) -> Result<BodiesBegun, String> {
        let t0 = Instant::now();
        let ta = crate::twin::arena(arena, hyg);
        let tw = crate::twin::resolve_bodies_no_meters(self, &ta, bodies, threads);
        let out = BodyRes {
            bodies: bodies.to_vec(),
            recs: tw.recs,
            off: tw.off,
            status: tw.status,
            gpu_ms: vec![],
            wall_ms: t0.elapsed().as_secs_f64() * 1e3,
            fuel: vec![],
            redone: false,
        };
        out.check(tw.count_status).map_err(|e| format!("body paths (CPU twin): {e}"))?;
        Ok(BodiesBegun { paths: Err(String::new()), t0, split: None, ready: Some(out) })
    }

    /// The counting pass of every body's paths, committed (for `body_paths_begin`); `None` if `bodies` is empty.
    pub fn body_count_begin(
        ctx: &MetalContext,
        arena: &ArenaView,
        bodies: &[u32],
    ) -> Result<Option<BodyCount>, String> {
        if bodies.is_empty() {
            return Ok(None);
        }
        Resolved::count_begin(ctx, arena, bodies, None, u64::MAX).map(Some)
    }
}

/// A header pass committed by `Resolved::body_heads_begin`.
#[must_use = "a begun header pass must be finished (or abandoned) before its results are read"]
pub struct HeadsBegun {
    /// The pass (`None` without bodies): records at `[0, total)`, status words at `[cap, cap + nb)` of its output.
    paths: Option<PathsBegun>,
    bodies: Vec<u32>,
    t0: Instant,
    /// Whether the counting pass completed without running out of fuel (known when `body_heads_begin` returns: it
    /// waits for that pass). When false the GPU pass cannot produce records and the CPU twin will replace them.
    count_ok: bool,
}

impl HeadsBegun {
    /// Whether the GPU counting pass succeeded (`false`: `finish` will redo the header pass on the CPU twin, so a
    /// caller can avoid committing work that reads the header path table, like collect, only to abandon it).
    pub fn count_alive(&self) -> bool {
        self.count_ok
    }

    /// Waits for the command buffers; the records as `resolve_body_heads` returns them, or its errors. If the kernels
    /// ran out of fuel, the CPU twin's records (`BodyRes::redone`), which nothing merged yet: the caller merges them
    /// (`Resolved::merge_body_paths`) after what read the header path table behind the pass (collect) is abandoned.
    pub fn finish(
        self,
        r: &Resolved,
        arena: &ArenaView,
        hyg: Option<Hygiene>,
        flags: &GpuBuffer<u32>,
    ) -> Result<BodyRes, String> {
        let Some(p) = self.paths else { return Ok(BodyRes { off: vec![0], ..Default::default() }) };
        let gpu = p.wait(&self.bodies);
        let mut out = r.or_twin(gpu, arena, hyg, &self.bodies, Some(flags))?;
        out.wall_ms = self.t0.elapsed().as_secs_f64() * 1e3;
        Ok(out)
    }

    /// Like [`HeadsBegun::finish`], but when the GPU header pass ran out of fuel and `have_all_bodies` is true (the
    /// caller already resolved every body leaf on the CPU twin), returns `Ok(None)` without running
    /// `twin::resolve_heads` so the caller can merge those existing records directly on the CPU.
    pub fn finish_or_reused(
        self,
        r: &Resolved,
        arena: &ArenaView,
        hyg: Option<Hygiene>,
        flags: &GpuBuffer<u32>,
        have_all_bodies: bool,
    ) -> Result<Option<BodyRes>, String> {
        let Some(p) = self.paths else { return Ok(Some(BodyRes { off: vec![0], ..Default::default() })) };
        let gpu = p.wait(&self.bodies);
        if have_all_bodies && r.limits.redo && gpu.as_ref().is_err_and(|e| crate::bound::is_fuel(e)) {
            return Ok(None);
        }
        let mut out = r.or_twin(gpu, arena, hyg, &self.bodies, Some(flags))?;
        out.wall_ms = self.t0.elapsed().as_secs_f64() * 1e3;
        Ok(Some(out))
    }

    /// Waits for what was committed, for a caller that fails or drops the results.
    pub fn abandon(self) {
        if let Some(p) = self.paths {
            p.abandon();
        }
    }
}

/// Every body's paths committed by `Resolved::body_paths_begin`.
#[must_use = "begun body paths must be finished (or abandoned) before their records are read"]
pub struct BodiesBegun {
    paths: Result<PathsBegun, String>,
    t0: Instant,
    /// The bodies split between the GPU and the CPU twin (`with_split`).
    split: Option<BodySplit>,
    /// Pre-resolved result from `Resolved::body_paths_cpu` (zero wait in `finish`).
    ready: Option<BodyRes>,
}

impl BodiesBegun {
    /// The pass was committed for `split.gpu` only (`body_count_begin` of those): `finish` adds the CPU twin's
    /// records of `split.cpu` (made by `BodySplit::run_twin`, or at the latest by `finish`).
    pub fn with_split(mut self, split: BodySplit) -> BodiesBegun {
        self.split = Some(split);
        self
    }

    /// The split given to `with_split`, for `BodySplit::run_twin`.
    pub fn split_mut(&mut self) -> Option<&mut BodySplit> {
        self.split.as_mut()
    }

    /// The pre-resolved body records when constructed via [`Resolved::body_paths_cpu`].
    pub fn ready_ref(&self) -> Option<&BodyRes> {
        self.ready.as_ref()
    }

    /// Waits; the records as `resolve_bodies` (without the merge) returns them for `bodies`, the leaves given to
    /// `body_count_begin` (with a split, the leaves the split was made of), resolved by the CPU twin if the kernels ran
    /// out of fuel (on `r`'s tables, `arena`, `hyg`), or the errors.
    pub fn finish(
        self,
        r: &Resolved,
        arena: &ArenaView,
        hyg: Option<Hygiene>,
        bodies: &[u32],
    ) -> Result<BodyRes, String> {
        let BodiesBegun { paths, t0, split, ready } = self;
        if let Some(res) = ready {
            assert_eq!(bodies.len(), res.bodies.len(), "body_paths_cpu: other bodies");
            return Ok(res);
        }
        let gpu_bodies = split.as_ref().map_or(bodies, |s| &s.gpu[..]);
        let gpu = paths.and_then(|p| {
            assert_eq!(gpu_bodies.len(), p.nb, "body_paths_begin: other bodies");
            p.wait(gpu_bodies)
        });
        let mut out = r.or_twin(gpu, arena, hyg, gpu_bodies, None)?;
        if let Some(s) = split {
            out = s.merge(r, arena, hyg, bodies, out)?;
        }
        out.wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(out)
    }

    /// Waits for what was committed, for a caller that drops the results.
    pub fn abandon(self) {
        if let Ok(p) = self.paths {
            p.abandon();
        }
    }
}

/// Every body's paths in two shares (`concorde-front`'s chain): the largest bodies, holding about `percent` of all
/// body nodes, resolved by the CPU twin (`run_twin`) while the GPU runs collect, and the rest by the kernels, queued
/// behind collect. The GPU pass is one thread per body and takes as long as its longest walks (on the std graph about
/// 21 ms of GPU time for every body, where the twin takes about 8 ms on 16 threads), so without its largest bodies it
/// ends sooner; the twin runs where the CPU would idle. Both give the same records (`tests/fuel_bound.rs`, the
/// `body_twin` example's `--gpu 0`), so the result is the GPU pass's over all bodies.
pub struct BodySplit {
    /// Per body (in the order given): whether the twin resolves it.
    cpu_of: Vec<bool>,
    /// The bodies of the GPU pass and of the twin, each in the order given.
    pub gpu: Vec<u32>,
    pub cpu: Vec<u32>,
    twin: Option<crate::twin::TwinOut>,
}

impl BodySplit {
    /// The bodies of size (arena nodes) at least that of the body at which the largest ones, taken in order of size,
    /// first hold `percent` of all their nodes go to the twin (ties included); the others to the GPU. `None` when
    /// either share would be empty.
    pub fn by_size(arena: &ArenaView, bodies: &[u32], percent: u32) -> Option<BodySplit> {
        let sizes = arena.size.as_slice();
        let size = |b: u32| sizes.get(b as usize).copied().unwrap_or(0) as u64;
        let total: u64 = bodies.iter().map(|&b| size(b)).sum();
        let want = total * percent.min(100) as u64 / 100;
        // The floor from the largest sizes down: a count per size (bodies are at most a few thousand nodes; this runs
        // right before the resolver's first command buffer), sorted sizes past `HIST`.
        let (mut sum, mut at) = (0u64, None);
        let mut take = |x: u64, n: u64| {
            if sum < want && n > 0 {
                sum += x * n.min((want - sum).div_ceil(x.max(1)));
                at = Some(x);
            }
        };
        let mut big: Vec<u64> = bodies.iter().map(|&b| size(b)).filter(|&x| x >= HIST as u64).collect();
        big.sort_unstable_by(|a, b| b.cmp(a));
        for &x in &big {
            take(x, 1);
        }
        let mut count = vec![0u64; HIST];
        for &b in bodies {
            let x = size(b);
            if x < HIST as u64 {
                count[x as usize] += 1;
            }
        }
        for x in (0..HIST).rev() {
            take(x as u64, count[x]);
        }
        let floor = at?;
        let cpu_of: Vec<bool> = bodies.iter().map(|&b| size(b) >= floor).collect();
        let (mut gpu, mut cpu) = (vec![], vec![]);
        for (&b, &c) in bodies.iter().zip(&cpu_of) {
            if c { cpu.push(b) } else { gpu.push(b) }
        }
        (!gpu.is_empty() && !cpu.is_empty()).then_some(BodySplit { cpu_of, gpu, cpu, twin: None })
    }

    /// The twin's records of the CPU share on `threads` threads (once the resolver's tables are final and the header
    /// pass has merged its records: it reads what the GPU pass reads).
    pub fn run_twin(&mut self, r: &Resolved, arena: &ArenaView, hyg: Option<Hygiene>, threads: usize) {
        if self.twin.is_none() {
            let ta = crate::twin::arena(arena, hyg);
            self.twin = Some(crate::twin::resolve_bodies_no_meters(r, &ta, &self.cpu, threads));
        }
    }

    /// The records of all `bodies` (the order the split was made of): `gpu`'s (the GPU pass's records of `self.gpu`)
    /// and the twin's, body by body, with the GPU pass's times and fuel rows. Fails as `or_twin` does if a twin loop
    /// ran out of its budget.
    fn merge(
        mut self,
        r: &Resolved,
        arena: &ArenaView,
        hyg: Option<Hygiene>,
        bodies: &[u32],
        gpu: BodyRes,
    ) -> Result<BodyRes, String> {
        assert_eq!(bodies.len(), self.cpu_of.len(), "BodySplit: other bodies");
        self.run_twin(r, arena, hyg, concorde_cpu::Capabilities::global().default_worker_threads());
        let tw = self.twin.take().expect("the twin ran");
        let cpu = BodyRes { recs: tw.recs, off: tw.off, status: tw.status, ..Default::default() };
        cpu.check(tw.count_status).map_err(|e| format!("body paths, the CPU share: {e}"))?;
        // Each body's source and index there, and its records' place; then the records copied on the shared pool
        // without spawning OS threads.
        let n = self.cpu_of.len();
        let (mut from, mut off, mut status) = (Vec::with_capacity(n), Vec::with_capacity(n + 1), Vec::with_capacity(n));
        let (mut g, mut c, mut at) = (0usize, 0usize, 0usize);
        for &on_cpu in &self.cpu_of {
            let (src, t) = if on_cpu {
                c += 1;
                (&cpu, c - 1)
            } else {
                g += 1;
                (&gpu, g - 1)
            };
            off.push(at as u32);
            at += src.of(t).len();
            status.push(src.status[t]);
            from.push((on_cpu, t));
        }
        off.push(at as u32);
        let mut recs: Vec<[u32; 3]> = Vec::with_capacity(at);
        if at > 0 {
            let parts = MERGE_THREADS.min(n.div_ceil(MERGE_MIN).max(1));
            let (from, off, cpu_r, gpu_r) = (&from, &off, &cpu, &gpu);
            let copy_range = |dst: *mut std::mem::MaybeUninit<[u32; 3]>, lo: usize, hi: usize| {
                let mut w = off[lo] as usize;
                for &(on_cpu, t) in &from[lo..hi] {
                    let s = if on_cpu { cpu_r.of(t) } else { gpu_r.of(t) };
                    // SAFETY: disjoint slice `off[lo]..off[hi] <= at <= recs.capacity()`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            s.as_ptr().cast::<std::mem::MaybeUninit<[u32; 3]>>(),
                            dst.add(w),
                            s.len(),
                        );
                    }
                    w += s.len();
                }
            };
            if parts <= 1 {
                copy_range(recs.spare_capacity_mut().as_mut_ptr(), 0, n);
            } else {
                let out_addr = recs.spare_capacity_mut().as_mut_ptr() as usize;
                concorde_cpu::shared_pool().for_each_claimed(parts, 0, |k| {
                    copy_range(out_addr as *mut std::mem::MaybeUninit<[u32; 3]>, n * k / parts, n * (k + 1) / parts);
                });
            }
        }
        // SAFETY: every element of `0..at` was initialized above.
        unsafe { recs.set_len(at) };
        Ok(BodyRes {
            bodies: bodies.to_vec(),
            recs,
            off,
            status,
            gpu_ms: gpu.gpu_ms.clone(),
            wall_ms: 0.0,
            fuel: gpu.fuel.clone(),
            redone: gpu.redone,
        })
    }
}

/// Body sizes `BodySplit::by_size` counts (larger ones it sorts).
const HIST: usize = 1 << 14;

/// Threads of `BodySplit::merge`'s copy, and the fewest bodies each takes.
const MERGE_THREADS: usize = 8;
const MERGE_MIN: usize = 2048;

/// The status words a pass's pools live in start as the resolver's (its lookup tables read `st::DYN_EXT`).
const _: () = assert!(st::ONE < st::POOL0);
