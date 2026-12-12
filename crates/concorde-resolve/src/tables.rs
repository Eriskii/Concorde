//! The buffers of one resolution: static inputs uploaded from the host, work lists, and the tables the later stages
//! read. `Resolved` is the output; every field is documented in `FORMAT.md`.

use crate::consts::{self, N_WK, slot};
use crate::input::ResolveInput;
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
        }
    }

    pub fn doubled(self) -> Self {
        Limits {
            items: self.items * 2,
            paths: self.paths * 2,
            defs: self.defs * 2,
            conts: self.conts * 2,
            imports: self.imports * 2,
            entries: self.entries * 2,
            pool_max: self.pool_max,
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

fn a<T: Copy>(ctx: &MetalContext, n: usize) -> Result<GpuBuffer<T>, String> {
    ctx.alloc_buffer::<T>(n.max(1))
}

impl Resolved {
    pub(crate) fn alloc(ctx: &MetalContext, input: &ResolveInput, lim: Limits) -> Result<Resolved, String> {
        let nc = input.crates.len();
        // Static inputs.
        let mut crates = Vec::new();
        let mut cname = Vec::new();
        let mut ext = Vec::new();
        let mut synth = Vec::new();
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
        }
        ext.sort_unstable();
        let mut segw_init = vec![0u32; nc * 4];
        for (k, c) in input.crates.iter().enumerate() {
            let ed = ((c.edition.max(2015) - 2015) / 3).min(3) as usize;
            let std_or_core = if c.no_std { w.core } else { w.std };
            segw_init[k * 4..k * 4 + 4].copy_from_slice(&[
                consts::seg::ROOT,
                std_or_core,
                w.prelude,
                w.rust_edition[ed],
            ]);
        }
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
        let mut segw = a::<u32>(ctx, nc * 4 + lim.imports * 4 + lim.imports * 4 + 64)?;
        segw.as_mut_slice()[..nc * 4].copy_from_slice(&segw_init);
        let imports_total = lim.imports + nc;
        Ok(Resolved {
            params,
            limits: lim,
            n_crates: nc,
            n_nodes_cap: input.arena.head.len(),
            args: ctx.alloc_zeroed(slot::N * 4)?,
            counts: ctx.alloc_zeroed(slot::N)?,
            status: ctx.alloc_zeroed(consts::st::WORDS)?,
            crates: ctx.upload_slice(&crates)?,
            cname: up(&cname)?,
            wk: ctx.upload_slice(&wk)?,
            ext_key: ctx.upload_slice(&ext.iter().map(|e| e.0).chain([0u64]).collect::<Vec<_>>())?,
            ext_val: up(&ext.iter().map(|e| e.1).collect::<Vec<_>>())?,
            mf_file: up(&mf_file)?,
            mf_decl: up(&mf_decl)?,
            synth: ctx.upload_slice(&synth)?,
            dummy: ctx.alloc_zeroed(4)?,
            dummy2: ctx.alloc_zeroed(4)?,
            inode: a(ctx, lim.items)?,
            pnode: a(ctx, lim.paths)?,
            iflags: a(ctx, lim.items)?,
            ipar: a(ctx, lim.items)?,
            s_def: a(ctx, lim.items)?,
            s_imp: a(ctx, lim.items)?,
            s_ent: a(ctx, lim.items)?,
            dnode: a(ctx, lim.defs)?,
            dinfo: a(ctx, lim.defs)?,
            d0: a(ctx, lim.defs)?,
            d1: a(ctx, lim.defs)?,
            dvis: a(ctx, lim.defs)?,
            s_cont: a(ctx, lim.defs)?,
            cont_def: a(ctx, lim.conts)?,
            cinfo: a(ctx, lim.conts)?,
            croot: a(ctx, nc)?,
            croot_def: a(ctx, nc)?,
            ekey: a(ctx, lim.entries)?,
            eperm: a(ctx, lim.entries)?,
            pre_val: a(ctx, lim.entries)?,
            pre_vis: a(ctx, lim.entries)?,
            eval: a(ctx, lim.entries)?,
            evis: a(ctx, lim.entries)?,
            epos: a(ctx, lim.entries)?,
            seg: a(ctx, lim.conts)?,
            gkey: a(ctx, lim.imports)?,
            gval: a(ctx, lim.imports)?,
            glob0: a(ctx, lim.imports)?,
            gtarget: ctx.alloc_zeroed(lim.imports.max(1))?,
            gseg: a(ctx, lim.conts)?,
            gp_of_imp: a(ctx, imports_total)?,
            imp_item: a(ctx, lim.imports)?,
            s_seg: a(ctx, lim.imports)?,
            s_glob: a(ctx, lim.imports)?,
            segw,
            imp0: a(ctx, imports_total)?,
            imp1: a(ctx, imports_total)?,
            imp2: a(ctx, imports_total)?,
            istate: ctx.alloc_zeroed(imports_total)?,
            // Per crate, the overflow word of `res_imp_emit`, then its pool.
            explicit_pre: ctx.alloc_zeroed(nc + 2)?,
            dyn_ext: ctx.alloc_zeroed(32)?,
            inject: ctx.upload_slice(&[w.core, w.std])?,
            pres: a(ctx, lim.paths)?,
            pflags: a(ctx, lim.paths)?,
            cprelude: ctx.alloc_zeroed(nc.max(1))?,
            stats: ResolveStats::default(),
        })
    }
}
