//! K2 on the GPU (`shaders/gpu2_probe.metal`; the twin is `probe::decide`): one thread per method call of the build,
//! the tables uploaded once.
//!
//! Fuel: every loop step of a thread (the steps the twin counts in `Decision::tests`) is charged to one `GpuFuel`
//! (cap `CAP`, no free steps) from its command buffer's pool (`POOL_PER_CALL` per call). Std hello: 2.36M steps for
//! 42,966 calls, at most 321 for one call, so the cap is 6x the most and the pool 4.7x the total. Calls are cut into
//! command buffers so that each buffer's worst case in the conservative class stays under `LIMIT_MS`.

use super::probe::{self, Decision, ProbeData, flag, st};
use concorde_gpu::{GpuBuffer, LibrarySpec, MetalContext, safety};
use concorde_ty::consts::{CONST_TAG, UNSET, ck, tf, tk};

const SRC: &str = include_str!("../../shaders/gpu2_probe.metal");

pub const CAP: u32 = 2048;
pub const POOL_PER_CALL: u64 = 256;
pub const OUT: usize = 32;
pub const LIMIT_MS: f64 = 45.0;
/// The status of a call whose thread ran out of fuel (the twin never has it).
pub const DRY: u32 = 5;

pub fn header() -> String {
    let mut h = String::from("#include <metal_stdlib>\nusing namespace metal;\n");
    let mut d = |name: &str, v: u32| h.push_str(&format!("#define {name} {v}u\n"));
    for (n, v) in [
        ("BOOL", tk::BOOL),
        ("CHAR", tk::CHAR),
        ("STR", tk::STR),
        ("NEVER", tk::NEVER),
        ("INT", tk::INT),
        ("UINT", tk::UINT),
        ("FLOAT", tk::FLOAT),
        ("TUPLE", tk::TUPLE),
        ("ARRAY", tk::ARRAY),
        ("SLICE", tk::SLICE),
        ("PTR_CONST", tk::PTR_CONST),
        ("PTR_MUT", tk::PTR_MUT),
        ("REF", tk::REF),
        ("REF_MUT", tk::REF_MUT),
        ("FN_DEF", tk::FN_DEF),
        ("FN_PTR", tk::FN_PTR),
        ("CLOSURE", tk::CLOSURE),
        ("ADT", tk::ADT),
        ("FOREIGN", tk::FOREIGN),
        ("DYN", tk::DYN),
        ("PARAM", tk::PARAM),
        ("ALIAS_PROJ", tk::ALIAS_PROJ),
        ("ALIAS_OPAQUE", tk::ALIAS_OPAQUE),
        ("ALIAS_INHERENT", tk::ALIAS_INHERENT),
        ("ALIAS_FREE", tk::ALIAS_FREE),
        ("INFER", tk::INFER),
        ("ERROR", tk::ERROR),
    ] {
        d(&format!("TK_{n}"), v);
    }
    d("CK_PARAM", ck::PARAM);
    d("CK_UNEVAL", ck::UNEVAL);
    d("CK_ERROR", ck::ERROR);
    d("CK_INFER", ck::INFER);
    d("TF_HAS_PARAM", tf::HAS_PARAM);
    d("TF_HAS_INFER", tf::HAS_INFER);
    d("P_VIRT", probe::VIRT);
    d("P_UNSET", UNSET);
    d("P_CONST", CONST_TAG);
    d("P_MAX_GEN", probe::MAX_GEN as u32);
    d("P_MAX_STACK", probe::MAX_STACK as u32);
    d("P_MATCH_FUEL", probe::MATCH_FUEL);
    d("P_MAX_STEPS", probe::MAX_STEPS as u32);
    d("P_MAX_INH", probe::MAX_INH as u32);
    d("P_MAX_TC", probe::MAX_TC as u32);
    d("P_MAX_HITS", probe::MAX_HITS as u32);
    d("P_OUT", OUT as u32);
    d("P_FLAG_BAD", flag::BAD_RECV);
    d("P_FLAG_INFER", flag::INFER);
    d("P_ST_INH", st::INH);
    d("P_ST_NEED", st::NEED);
    d("P_ST_NONE", st::NONE);
    d("P_ST_CPU", st::CPU);
    d("P_ST_DRY", DRY);
    h.push_str(safety::FUEL_MSL);
    h
}

pub fn specs() -> Vec<LibrarySpec<'static>> {
    let h: &'static str = Box::leak(header().into_boxed_str());
    let sources: &'static [(&'static str, &'static str)] =
        Box::leak(vec![("header", h), ("gpu2_probe", SRC)].into_boxed_slice());
    vec![LibrarySpec { label: "concorde-check/gpu2_probe", sources, kernels: &["g2p_probe"] }]
}

/// Mirrors `struct PParams`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PParams {
    n: u32,
    boxed: u32,
    n_dr: u32,
    n_sl: u32,
    n_ih: u32,
    n_mb: u32,
    cap: u32,
    n_defs: u32,
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    /// GPU time, summed over the command buffers.
    pub gpu_ms: f64,
    pub buffers: usize,
    pub worst_ms: f64,
    pub pool_used: u64,
    pub dry: u32,
}

/// The worst case of a command buffer of `calls` calls in the conservative class.
pub fn worst_ms(calls: usize) -> f64 {
    safety::branchy_buffer_ms(&[CAP as u64], 0, calls as u64 * POOL_PER_CALL)
}

/// Calls per command buffer at most.
pub fn calls_per_buffer() -> usize {
    let mut n = 1usize << 20;
    while n > 1 && worst_ms(n) > LIMIT_MS {
        n /= 2;
    }
    n
}

pub struct ProbeGpu {
    ctx: MetalContext,
    tables: Vec<GpuBuffer<u32>>,
    out: GpuBuffer<u32>,
    prm: PParams,
}

fn up(ctx: &MetalContext, v: &[u32]) -> Result<GpuBuffer<u32>, String> {
    if v.is_empty() { ctx.alloc_zeroed::<u32>(1) } else { ctx.upload_slice(v) }
}

impl ProbeGpu {
    /// Uploads the workload's tables (buffers 0..24 of `g2p_probe`).
    pub fn new(d: &ProbeData) -> Result<ProbeGpu, String> {
        let mut ctx = MetalContext::empty()?;
        ctx.add_libraries(&specs())?;
        let ents: Vec<u32> = d.ents.iter().flatten().copied().collect();
        let lists: [&[u32]; 24] = [
            &ents,
            &d.pool,
            &d.recv,
            &d.name,
            &d.env,
            &d.flags,
            &d.scope_off,
            &d.scope,
            &d.dr_env,
            &d.dr_ty,
            &d.dr_val,
            &d.sl_key,
            &d.sl_val,
            &d.ih_simp,
            &d.ih_name,
            &d.ih_off,
            &d.ih_impl,
            &d.ih_item,
            &d.mb_name,
            &d.mb_off,
            &d.mb_trait,
            &d.mb_item,
            &d.def_input0,
            &d.def_ngen,
        ];
        let tables = lists.iter().map(|v| up(&ctx, v)).collect::<Result<Vec<_>, _>>()?;
        let out = ctx.alloc_buffer::<u32>(d.n().max(1) * OUT)?;
        let prm = PParams {
            n: d.n() as u32,
            boxed: d.boxed,
            n_dr: d.dr_ty.len() as u32,
            n_sl: d.sl_key.len() as u32,
            n_ih: d.ih_simp.len() as u32,
            n_mb: d.mb_name.len() as u32,
            cap: CAP,
            n_defs: d.def_input0.len() as u32,
        };
        Ok(ProbeGpu { ctx, tables, out, prm })
    }

    /// Decides every call; `Err` only on a GPU failure. Calls whose thread ran out of fuel come back `DRY`.
    pub fn run(&mut self, d: &ProbeData) -> Result<(Vec<Decision>, Report), String> {
        let n = d.n();
        let per = calls_per_buffer();
        let mut rep = Report { worst_ms: worst_ms(per.min(n)), ..Default::default() };
        let mut lo = 0usize;
        while lo < n {
            let hi = (lo + per).min(n);
            let pool = (hi - lo) as u64 * POOL_PER_CALL;
            let mut fp = self.ctx.alloc_buffer::<u32>(1)?;
            fp.as_mut_slice()[0] = pool as u32;
            let status = self.ctx.alloc_zeroed::<u32>(1)?;
            let b = self.ctx.begin_batch()?;
            b.bind_pipeline(self.ctx.pipeline("g2p_probe"));
            for (i, t) in self.tables.iter().enumerate() {
                b.set_buffer(i, t);
            }
            // The calls `lo..hi`: their per-call arrays and outputs from `lo` on.
            for (i, w) in [(2usize, 1usize), (3, 1), (4, 1), (5, 1), (6, 1)] {
                b.set_buffer_offset(i, &self.tables[i], 4 * w * lo);
            }
            b.set_buffer_offset(24, &self.out, 4 * OUT * lo);
            let prm = PParams { n: (hi - lo) as u32, ..self.prm };
            b.set_bytes(25, &prm);
            b.set_buffer(26, &status);
            b.set_buffer(30, &fp);
            b.dispatch_threads(hi - lo, 64);
            rep.gpu_ms += b.commit_and_wait()?;
            rep.buffers += 1;
            rep.pool_used += pool - fp.as_slice()[0] as u64;
            lo = hi;
        }
        let o = self.out.as_slice();
        let mut out = Vec::with_capacity(n);
        for c in 0..n {
            let w = &o[c * OUT..(c + 1) * OUT];
            let nh = (w[6] as usize).min(probe::MAX_HITS);
            let nch = w[8] as usize;
            rep.dry += (w[0] == DRY) as u32;
            out.push(Decision {
                status: w[0],
                step: w[1],
                mode: w[2],
                item: w[3],
                n_inh: w[4],
                n_tc: w[5],
                n_hits: w[6],
                hits: (0..nh).map(|k| (w[9 + 2 * k], w[10 + 2 * k])).collect(),
                chain: w[17..17 + nch].to_vec(),
                tests: w[7],
            });
        }
        Ok((out, rep))
    }
}
