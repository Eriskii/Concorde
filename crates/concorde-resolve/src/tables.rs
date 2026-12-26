//! The buffers of one resolution: static inputs uploaded from the host, work lists, and the tables the later stages
//! read. `Resolved` is the output; every field is documented in `FORMAT.md`.

use crate::consts::{self, N_WK, slot};
use crate::input::{Hygiene, ResolveInput};
use concorde_gpu::{GpuBuffer, MetalContext};

/// Mirrors `struct Params` in `shaders/tables.metal`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Params {
    pub n_crates: u32,
    pub n_ext: u32,
    pub n_mf: u32,
    pub has_dead: u32,
    pub sym_bits: u32,
    pub n_syms: u32,
    pub items_cap: u32,
    pub defs_cap: u32,
    pub imports_cap: u32,
    pub entries_cap: u32,
    pub conts_cap: u32,
    pub has_hyg: u32,
    pub n_defs: u32,
    pub locals_cap: u32,
    pub n_bodies: u32,
    pub out_cap: u32,
    /// Body resolution: the number of hygiene contexts when `ctx_crate` holds the def-site table too (`Hygiene`).
    pub n_ctx: u32,
    /// The word of the status buffer bound with the lookup tables that holds the command buffer's pool
    /// (`consts::st::POOL0..`), for the kernels with no buffer slot left for it.
    pub pool: u32,
    /// 1 in a wide run (`Limits::wide`): the kernels that have one take their wide cap (`consts::cap::WIDE_*`).
    pub wide: u32,
    /// A dispatch cut into `parts` parts (0 or 1: one) takes part `part` of its threads (`res_paths`, the body
    /// resolver's paths and header pass): `crate::gpu::part_range`.
    pub part: u32,
    pub parts: u32,
    /// Rows of the table of the crate roots' `extern crate` items (`Resolved::dyn_ext`).
    pub dyn_cap: u32,
}

/// Capacities of the work lists (derived from the arena size; an overflow is reported and the run repeated).
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub items: usize,
    pub paths: usize,
    pub defs: usize,
    pub conts: usize,
    pub imports: usize,
    pub entries: usize,
    /// Every command buffer's pool at most this many steps (`consts::pool`); `u64::MAX` but in tests of the fuel
    /// bound (`tests/fuel_bound.rs`). `Resolved::limits` keeps it for the body resolver and the queries.
    pub pool_max: u64,
    /// The wide caps (`consts::cap::WIDE_*`): the run after one whose threads ran out of fuel (`pipeline.rs`).
    pub wide: bool,
    /// Whether a stage that runs out of fuel is redone (the header resolution wide, the body resolver and the header
    /// pass on their CPU twin) instead of failing; off only in tests of the fuel bound.
    pub redo: bool,
    /// Rows of the table of the crate roots' `extern crate` items (`Resolved::dyn_ext`), at least: the table has one
    /// per extern prelude entry too (a front that puts those items into the extern prelude needs no more).
    pub dyn_ext: usize,
}

impl Limits {
    /// Capacities from the arena size: the ratios measured on core+alloc+std (items 9.5% of the nodes, paths 17%,
    /// defs 8.4%; with the item-position expansion of concorde-front's std graph: items 11.9%, paths 22%, defs 10.8%, containers 0.23%, imports 1%, entries 6.4%) with a margin, and floors for small inputs. Memory
    /// matters: the driver wires every buffer a command buffer references (about 8 ms per 64 MiB), so capacities
    /// that are not tight cost milliseconds. An overflow is detected and the run repeated with doubled capacities.
    pub fn for_nodes(n: usize) -> Self {
        let f = |num: usize, den: usize, floor: usize| (n * num / den).max(floor);
        Limits {
            items: f(3, 20, 256),
            paths: f(1, 4, 256),
            defs: f(1, 8, 256),
            conts: f(1, 64, 64),
            imports: f(1, 60, 64),
            entries: f(1, 11, 256),
            pool_max: u64::MAX,
            wide: false,
            redo: true,
            dyn_ext: 32,
        }
    }

    /// These limits with the wide caps (`consts::cap::WIDE_*`).
    pub fn widened(self) -> Self {
        Limits { wide: true, ..self }
    }

    pub fn doubled(self) -> Self {
        Limits {
            items: self.items * 2,
            paths: self.paths * 2,
            defs: self.defs * 2,
            conts: self.conts * 2,
            imports: self.imports * 2,
            entries: self.entries * 2,
            dyn_ext: self.dyn_ext * 2,
            ..self
        }
    }
}

pub fn bits(n: usize) -> u32 {
    (usize::BITS - n.max(1).leading_zeros()).max(1)
}

/// Everything resolution produced. Buffers are valid after the batch that produced them completed.
pub struct Resolved {
    pub params: Params,
    pub limits: Limits,
    pub n_crates: usize,
    pub n_nodes_cap: usize,
    pub args: GpuBuffer<u32>,
    /// List lengths, indexed by `consts::slot`.
    pub counts: GpuBuffer<u32>,
    /// Mirror of `counts` spaced by `slot::STRIDE` (`64` `u32`s = `256` bytes) per slot, for `constant uint&` buffer
    /// bindings (which require 256-byte offset alignment on `MTLGPUFamilyMac2` / `Apple Paravirtual device`).
    pub counts_aligned: GpuBuffer<u32>,
    /// Counters and error words, indexed by `consts::st`.
    pub status: GpuBuffer<u32>,
    // Static inputs.
    pub crates: GpuBuffer<[u32; 4]>,
    pub cname: GpuBuffer<u32>,
    pub wk: GpuBuffer<u32>,
    pub ext_key: GpuBuffer<u64>,
    pub ext_val: GpuBuffer<u32>,
    pub mf_file: GpuBuffer<u32>,
    pub mf_decl: GpuBuffer<u32>,
    pub synth: GpuBuffer<[u32; 4]>,
    pub dummy: GpuBuffer<u32>,
    pub dummy2: GpuBuffer<u32>,
    // Item list.
    pub inode: GpuBuffer<u32>,
    pub pnode: GpuBuffer<u32>,
    pub iflags: GpuBuffer<u32>,
    pub ipar: GpuBuffer<u32>,
    pub s_def: GpuBuffer<u32>,
    pub s_imp: GpuBuffer<u32>,
    pub s_ent: GpuBuffer<u32>,
    // Defs.
    pub dnode: GpuBuffer<u32>,
    pub dinfo: GpuBuffer<[u32; 4]>,
    pub d0: GpuBuffer<[u32; 4]>,
    pub d1: GpuBuffer<[u32; 4]>,
    pub dvis: GpuBuffer<u32>,
    pub s_cont: GpuBuffer<u32>,
    // Containers.
    pub cont_def: GpuBuffer<u32>,
    pub cinfo: GpuBuffer<[u32; 4]>,
    pub croot: GpuBuffer<u32>,
    pub croot_def: GpuBuffer<u32>,
    // Name table.
    pub ekey: GpuBuffer<u64>,
    pub eperm: GpuBuffer<u32>,
    pub pre_val: GpuBuffer<u32>,
    pub pre_vis: GpuBuffer<u32>,
    pub eval: GpuBuffer<u32>,
    pub evis: GpuBuffer<u32>,
    pub epos: GpuBuffer<u32>,
    pub seg: GpuBuffer<[u32; 2]>,
    // Globs.
    pub gkey: GpuBuffer<u64>,
    pub gval: GpuBuffer<u32>,
    pub glob0: GpuBuffer<[u32; 4]>,
    pub gtarget: GpuBuffer<u32>,
    pub gseg: GpuBuffer<[u32; 2]>,
    pub gp_of_imp: GpuBuffer<u32>,
    // Imports.
    pub imp_item: GpuBuffer<u32>,
    pub s_seg: GpuBuffer<u32>,
    pub s_glob: GpuBuffer<u32>,
    pub segw: GpuBuffer<u32>,
    pub imp0: GpuBuffer<[u32; 4]>,
    pub imp1: GpuBuffer<[u32; 4]>,
    pub imp2: GpuBuffer<[u32; 4]>,
    pub istate: GpuBuffer<u32>,
    pub explicit_pre: GpuBuffer<u32>,
    pub dyn_ext: GpuBuffer<[u32; 4]>,
    pub inject: GpuBuffer<u32>,
    // Header paths: `pres[p]` is the `Res` of path node `pnode[p]`, `pflags[p]` its `pf` flags and unresolved segments.
    pub pres: GpuBuffer<u32>,
    pub pflags: GpuBuffer<u32>,
    pub cprelude: GpuBuffer<u32>,
    /// Precomputed 64-bit bloom filter over `wk[wk::PRIM0..wk::PRIM0 + 19]` (`Tab::of` copies this in O(1)).
    pub prim_bloom: u64,
    pub stats: ResolveStats,
}

/// Timings and round counts of a resolution.
#[derive(Clone, Debug, Default)]
pub struct ResolveStats {
    /// GPU time of each command buffer (setup + first rounds, then any continuation).
    pub gpu_ms: Vec<f64>,
    /// Host time of encoding and waiting, per batch.
    pub wall_ms: Vec<f64>,
    /// Rounds of the import fixpoint that changed something.
    pub rounds: usize,
    pub lenient_pass: bool,
    /// Host time spent allocating the buffers.
    pub alloc_ms: f64,
    /// Host time from the start of the first batch to its commit (encoding and scratch allocation).
    pub encode_ms: f64,
    pub retries: usize,
    /// Per command buffer (`crate::bound`): its name, the steps its threads took, its pools, its worst case in ms.
    pub fuel: Vec<(&'static str, u64, u64, f64)>,
}

impl Resolved {
    /// The hygiene tables the kernels bind (`tok_ctx`, `ctx_crate`), placeholders without hygiene.
    pub(crate) fn hygiene_bufs<'a>(&'a self, hyg: Option<Hygiene<'a>>) -> (&'a GpuBuffer<u32>, &'a GpuBuffer<u32>) {
        match hyg {
            Some(h) => (h.tok_ctx, h.ctx_crate),
            None => (&self.dummy, &self.dummy2),
        }
    }

    /// Releases the 20 header-resolution scratch Metal buffers that are never read once `resolve_headers` completes
    /// (`inode`, `iflags`, `ipar`, `s_def`, `s_imp`, `s_ent`, `dnode`, `dinfo`, `s_cont`, `pre_vis`, `gkey`, `gval`,
    /// `imp_item`, `s_seg`, `s_glob`, `mf_file`, `mf_decl`, `synth`, `explicit_pre`, `inject`), replacing each with a
    /// zero-alloc handle aliasing the 16-byte `self.dummy` sentinel so ~25–120+ MiB of shared Metal memory per crate
    /// returns to the OS before `collect`/`prep`/`check`.
    pub fn release_scratch(&mut self) {
        let d32 = || self.dummy.reinterpret::<u32>();
        let d64 = || self.dummy.reinterpret::<u64>();
        let d128 = || self.dummy.reinterpret::<[u32; 4]>();
        self.inode = d32();
        self.iflags = d32();
        self.ipar = d32();
        self.s_def = d32();
        self.s_imp = d32();
        self.s_ent = d32();
        self.dnode = d32();
        self.dinfo = d128();
        self.s_cont = d32();
        self.pre_vis = d32();
        self.gkey = d64();
        self.gval = d32();
        self.imp_item = d32();
        self.s_seg = d32();
        self.s_glob = d32();
        self.mf_file = d32();
        self.mf_decl = d32();
        self.synth = d128();
        self.explicit_pre = d32();
        self.inject = d32();
    }

    /// Releases `eperm`, `pre_val`, `epos`, `segw`, `imp2`, and `istate` once duplicate-definition checking
    /// (`Resolved::duplicate_defs`) and optional front import tracing (`Resolved::imports`) have completed
    /// (`Front::into_world`): frees ~20–65+ MiB of import/entry Metal tables per crate before `prep`/`check`/`lower`.
    pub fn release_dup_scratch(&mut self) {
        let d32 = || self.dummy.reinterpret::<u32>();
        let d128 = || self.dummy.reinterpret::<[u32; 4]>();
        self.eperm = d32();
        self.pre_val = d32();
        self.epos = d32();
        self.segw = d32();
        self.imp2 = d128();
        self.istate = d32();
    }
}

fn a<T: Copy>(ctx: &MetalContext, n: usize) -> Result<GpuBuffer<T>, String> {
    ctx.alloc_buffer::<T>(n.max(1))
}

impl Resolved {
    /// The tables of a resolution with limits `lim`, those whose sizes come from the limits taken from `reserve` where
    /// they fit (`crate::reserve`).
    pub(crate) fn alloc_from(
        ctx: &MetalContext,
        input: &ResolveInput,
        lim: Limits,
        reserve: Option<crate::reserve::Reserve>,
    ) -> Result<Resolved, String> {
        let nc = input.crates.len();
        let (mut crates, mut cname, mut ext, mut synth) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut segw_init = vec![0u32; nc * 4];
        let w = input.wk;
        for (k, c) in input.crates.iter().enumerate() {
            let ed = ((c.edition.max(2015) - 2015) / 3).min(3);
            crates.push([c.root_node, c.node_lo, c.node_hi, ed | (c.no_core as u32) << 8 | (c.no_std as u32) << 9]);
            cname.push(c.name);
            for &(name, target) in &c.extern_prelude {
                ext.push(((k as u64) << 32 | name as u64, target));
            }
            // The injected prelude `::std::prelude::rust_20xx` (or `core`): inactive for `no_core` crates and when a
            // needed symbol does not occur anywhere.
            let std_or_core = if c.no_std { w.core } else { w.std };
            let edn = w.rust_edition[ed as usize];
            let ok = !c.no_core && std_or_core != consts::NONE && w.prelude != consts::NONE && edn != consts::NONE;
            synth.push([if ok { 0 } else { consts::imp::INACTIVE }, if ok { 4 } else { 0 }, 0, 0]);
            segw_init[k * 4..k * 4 + 4].copy_from_slice(&[consts::seg::ROOT, std_or_core, w.prelude, edn]);
        }
        ext.sort_unstable();
        let mut wk = [consts::NONE; N_WK];
        wk.copy_from_slice(&w.syms);
        let params = Params {
            n_crates: nc as u32,
            n_ext: ext.len() as u32,
            n_mf: input.mod_files.len() as u32,
            has_dead: input.dead.is_some() as u32,
            sym_bits: bits(input.n_symbols + lim.imports + nc + 1),
            n_syms: input.n_symbols as u32,
            items_cap: lim.items as u32,
            defs_cap: lim.defs as u32,
            imports_cap: lim.imports as u32,
            entries_cap: lim.entries as u32,
            conts_cap: lim.conts as u32,
            has_hyg: input.hygiene.is_some() as u32,
            n_ctx: input.hygiene.map_or(0, |h| h.n_ctx),
            wide: lim.wide as u32,
            dyn_cap: lim.dyn_ext.max(ext.len()) as u32,
            ..Default::default()
        };
        let key_bits = bits(lim.conts) + 2 + params.sym_bits;
        if key_bits > 64 {
            return Err(format!(
                "name table keys need {key_bits} bits (container {}, name {})",
                bits(lim.conts),
                params.sym_bits
            ));
        }
        let up = |v: &[u32]| ctx.upload_slice(if v.is_empty() { &[0u32][..] } else { v });
        let mf_file: Vec<u32> = input.mod_files.iter().map(|m| m.file_node).collect();
        let mf_decl: Vec<u32> = input.mod_files.iter().map(|m| m.decl_node).collect();
        let mut t = crate::reserve::tables(ctx, lim, nc, reserve)?;
        t.segw.as_mut_slice()[..nc * 4].copy_from_slice(&segw_init);
        let dummy = ctx.alloc_zeroed::<u32>(4)?;
        let dummy2 = dummy.reinterpret::<u32>();
        Ok(Resolved {
            params,
            limits: lim,
            n_crates: nc,
            n_nodes_cap: input.arena.head.len(),
            args: ctx.alloc_zeroed(slot::N * 4)?,
            counts: ctx.alloc_zeroed(slot::N)?,
            counts_aligned: ctx.alloc_zeroed(slot::N * slot::STRIDE)?,
            status: ctx.alloc_zeroed(consts::st::WORDS)?,
            crates: ctx.upload_slice(&crates)?,
            cname: up(&cname)?,
            wk: ctx.upload_slice(&wk)?,
            ext_key: ctx.upload_slice(&ext.iter().map(|e| e.0).chain([0u64]).collect::<Vec<_>>())?,
            ext_val: up(&ext.iter().map(|e| e.1).collect::<Vec<_>>())?,
            mf_file: up(&mf_file)?,
            mf_decl: up(&mf_decl)?,
            synth: ctx.upload_slice(&synth)?,
            dummy,
            dummy2,
            inode: t.inode,
            pnode: t.pnode,
            iflags: t.iflags,
            ipar: t.ipar,
            s_def: t.s_def,
            s_imp: t.s_imp,
            s_ent: t.s_ent,
            dnode: t.dnode,
            dinfo: t.dinfo,
            d0: t.d0,
            d1: t.d1,
            dvis: t.dvis,
            s_cont: t.s_cont,
            cont_def: t.cont_def,
            cinfo: t.cinfo,
            croot: a(ctx, nc)?,
            croot_def: a(ctx, nc)?,
            ekey: t.ekey,
            eperm: t.eperm,
            pre_val: t.pre_val,
            pre_vis: t.pre_vis,
            eval: t.eval,
            evis: t.evis,
            epos: t.epos,
            seg: t.seg,
            gkey: t.gkey,
            gval: t.gval,
            glob0: t.glob0,
            gtarget: t.gtarget,
            gseg: t.gseg,
            gp_of_imp: t.gp_of_imp,
            imp_item: t.imp_item,
            s_seg: t.s_seg,
            s_glob: t.s_glob,
            segw: t.segw,
            imp0: t.imp0,
            imp1: t.imp1,
            imp2: t.imp2,
            istate: t.istate,
            // Per crate, the overflow word of `res_imp_emit`, then its pool.
            explicit_pre: ctx.alloc_zeroed(nc + 2)?,
            dyn_ext: ctx.alloc_zeroed(params.dyn_cap as usize)?,
            inject: ctx.upload_slice(&[w.core, w.std])?,
            pres: t.pres,
            pflags: t.pflags,
            cprelude: ctx.alloc_zeroed(nc.max(1))?,
            prim_bloom: crate::twin::Tab::compute_prim_bloom(&wk),
            stats: ResolveStats::default(),
        })
    }
}
