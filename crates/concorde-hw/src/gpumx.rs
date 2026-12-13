//! The GPU's arithmetic units, measured: plain fused multiply-adds, simdgroup matrices, and Metal 4 tensor ops
//! (`mpp::tensor_ops::matmul2d`, the route to the M5's per-core matrix units) in fp16 and int8, plus the boolean
//! matrix closure built from them.
//!
//! GPU safety (rule 0): every kernel's loops have a count the host sets and a cap in the shader (`HW_MAX_ROUNDS`), the
//! matmuls have no loop of their own; each command buffer's worst case is computed from conservative rates
//! (`WORST_FLOPS_PER_MS`, about 20x below the measured ones) and checked against the 50 ms target before the commit
//! (`concorde_mk::budget::check`); the tripwire is checked before and after every command buffer; results are compared
//! with CPU twins (`tests/gpumx.rs`).

use std::collections::HashMap;
use std::time::Instant;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandEncoder, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLDevice, MTLLanguageVersion, MTLLibrary, MTLSize,
};

use concorde_gpu::GpuBuffer;
use concorde_mk::budget;
use concorde_mk::rig::{Cmd, Rig, refuse_if_tripped, wait};

const MX_SRC: &str = include_str!("../shaders/hw_mx.metal");
const TENSOR_SRC: &str = include_str!("../shaders/hw_tensor.metal");

/// Conservative arithmetic rate for the worst case of a command buffer: 0.5 TFLOP/s (the measured fp16 rates are
/// 10-20x more), in flops per ms.
pub const WORST_FLOPS_PER_MS: f64 = 0.5e9;

/// A dispatch's worst case in ms, from its arithmetic.
pub fn worst_ms(flops: f64) -> f64 {
    flops / WORST_FLOPS_PER_MS + 0.1
}

type Pso = ProtocolObject<dyn MTLComputePipelineState>;

pub struct Mx {
    pub rig: Rig,
    psos: HashMap<&'static str, Retained<Pso>>,
    /// Wall ms of compiling each library (`hw_mx`, `hw_tensor`) and making its pipelines.
    pub compile_ms: Vec<(&'static str, f64)>,
}

/// A buffer argument of any element type.
pub trait Arg {
    fn raw_buffer(&self) -> &ProtocolObject<dyn objc2_metal::MTLBuffer>;
}

impl<T: Copy> Arg for GpuBuffer<T> {
    fn raw_buffer(&self) -> &ProtocolObject<dyn objc2_metal::MTLBuffer> {
        self.raw()
    }
}

impl Mx {
    /// The guarded context (GPU lock, watchdog, tripwire refusal) and both libraries, compiled for Metal 4. `salt`
    /// (a comment appended to the source) defeats the OS shader cache, to measure a cold compile.
    pub fn new(salt: Option<&str>) -> Result<Mx, String> {
        refuse_if_tripped();
        let rig = Rig::new()?;
        let mut mx = Mx { rig, psos: HashMap::new(), compile_ms: vec![] };
        mx.library("hw_mx", MX_SRC, &["hw_alu_f32", "hw_alu_f16", "hw_sg_f16", "hw_bool_i32", "hw_bool_f32"], salt)?;
        mx.library("hw_tensor", TENSOR_SRC, &["hw_tmm_f16", "hw_tmm_i8"], salt)?;
        Ok(mx)
    }

    fn library(
        &mut self,
        label: &'static str,
        src: &str,
        kernels: &[&'static str],
        salt: Option<&str>,
    ) -> Result<(), String> {
        let t = Instant::now();
        let text = match salt {
            Some(s) => format!("{src}\n// salt {s}\n"),
            None => src.to_string(),
        };
        let dev = self.rig.device();
        let opts = MTLCompileOptions::new();
        opts.setLanguageVersion(MTLLanguageVersion::Version4_0);
        let lib = dev
            .newLibraryWithSource_options_error(&NSString::from_str(&text), Some(&opts))
            .map_err(|e| format!("{label}: {}", e.localizedDescription()))?;
        for &k in kernels {
            let f = lib.newFunctionWithName(&NSString::from_str(k)).ok_or_else(|| format!("no kernel {k}"))?;
            let p = dev
                .newComputePipelineStateWithFunction_error(&f)
                .map_err(|e| format!("{k}: {}", e.localizedDescription()))?;
            self.psos.insert(k, p);
        }
        self.compile_ms.push((label, t.elapsed().as_secs_f64() * 1e3));
        Ok(())
    }

    pub fn pso(&self, k: &str) -> &Pso {
        &self.psos[k]
    }

    /// One command buffer: `encode` fills it, its worst case `worst` (ms) is checked first, the tripwire before and
    /// after. Returns the GPU ms.
    pub fn run(&self, label: &'static str, worst: f64, encode: impl FnOnce(&Cmd)) -> Result<f64, String> {
        budget::check(label, worst)?;
        refuse_if_tripped();
        let cmd = self.rig.command_buffer()?;
        encode(&cmd);
        let flight = concorde_gpu::register_command_buffer(&cmd, label);
        cmd.commit();
        let r = wait(&cmd, flight);
        refuse_if_tripped();
        let (s, e) = r?;
        Ok(e.saturating_sub(s) as f64 / 1e6)
    }

    pub fn alloc<T: Copy>(&self, len: usize) -> Result<GpuBuffer<T>, String> {
        self.rig.ctx.alloc_zeroed(len.max(16))
    }

    pub fn upload<T: Copy>(&self, data: &[T]) -> Result<GpuBuffer<T>, String> {
        let mut b = self.alloc::<T>(data.len())?;
        b.as_mut_slice()[..data.len()].copy_from_slice(data);
        Ok(b)
    }
}

/// Encodes one dispatch: buffers at 0.., `params` as bytes at the next index, a 2-D grid of threadgroups.
pub fn dispatch<P: Copy>(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pso: &Pso,
    bufs: &[&dyn Arg],
    params: Option<&P>,
    groups: (usize, usize),
    tg: usize,
) {
    enc.setComputePipelineState(pso);
    for (i, b) in bufs.iter().enumerate() {
        // SAFETY: the command buffer retains the bound buffers.
        unsafe { enc.setBuffer_offset_atIndex(Some(b.raw_buffer()), 0, i) };
    }
    if let Some(p) = params {
        let ptr = std::ptr::NonNull::from(p).cast();
        // SAFETY: plain data of a few bytes.
        unsafe { enc.setBytes_length_atIndex(ptr, std::mem::size_of::<P>(), bufs.len()) };
    }
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        MTLSize { width: groups.0, height: groups.1, depth: 1 },
        MTLSize { width: tg, height: 1, depth: 1 },
    );
}

/// Opens a compute encoder on `cmd`, runs `f` with it, ends it.
pub fn with_encoder(cmd: &Cmd, f: impl FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>)) {
    let enc = cmd.computeCommandEncoder().expect("compute encoder");
    f(&enc);
    enc.endEncoding();
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Mnk {
    pub m: u32,
    pub n: u32,
    pub k: u32,
}

/// The tensor-op grid for an M x N result.
pub fn tmm_groups(m: usize, n: usize) -> (usize, usize) {
    (n.div_ceil(32), m.div_ceil(64))
}

impl Mx {
    /// Plain fma throughput: `threads` threads of `rounds` steps of 8 fma (`f16`: on half2, 16 fma). GPU ms.
    pub fn alu(&self, f16: bool, threads: usize, rounds: u32) -> Result<f64, String> {
        let out = self.alloc::<u32>(threads)?;
        let lanes = if f16 { 16.0 } else { 8.0 };
        let flops = threads as f64 * rounds as f64 * lanes * 2.0;
        let k = if f16 { "hw_alu_f16" } else { "hw_alu_f32" };
        self.run("hw_alu", worst_ms(flops), |cmd| {
            with_encoder(cmd, |enc| dispatch(enc, self.pso(k), &[&out], Some(&rounds), (threads / 256, 1), 256))
        })
    }

    /// simdgroup_matrix throughput: `groups` threadgroups of 4 simdgroups, each `rounds` steps of four 8x8x8 products.
    pub fn simdgroup(&self, groups: usize, rounds: u32) -> Result<f64, String> {
        let out = self.alloc::<f32>(groups * 4 * 64)?;
        let flops = groups as f64 * 4.0 * rounds as f64 * 4.0 * 512.0 * 2.0;
        self.run("hw_sg", worst_ms(flops), |cmd| {
            with_encoder(cmd, |enc| dispatch(enc, self.pso("hw_sg_f16"), &[&out], Some(&rounds), (groups, 1), 128))
        })
    }

    /// C = A B in fp16 (fp32 result) by tensor ops; `a` M x K and `b` K x N row-major fp16 bits. (C, GPU ms).
    pub fn matmul_f16(&self, a: &[u16], b: &[u16], m: usize, n: usize, k: usize) -> Result<(Vec<f32>, f64), String> {
        let (ba, bb, bc) = (self.upload(a)?, self.upload(b)?, self.alloc::<f32>(m * n)?);
        let d = Mnk { m: m as u32, n: n as u32, k: k as u32 };
        let ms = self.run("hw_tmm_f16", worst_ms(2.0 * (m * n * k) as f64), |cmd| {
            with_encoder(cmd, |enc| {
                dispatch(enc, self.pso("hw_tmm_f16"), &[&ba, &bb, &bc], Some(&d), tmm_groups(m, n), 128)
            })
        })?;
        Ok((bc.as_slice()[..m * n].to_vec(), ms))
    }

    /// C = A B in int8 (int32 result) by tensor ops. (C, GPU ms).
    pub fn matmul_i8(&self, a: &[i8], b: &[i8], m: usize, n: usize, k: usize) -> Result<(Vec<i32>, f64), String> {
        let (ba, bb, bc) = (self.upload(a)?, self.upload(b)?, self.alloc::<i32>(m * n)?);
        let d = Mnk { m: m as u32, n: n as u32, k: k as u32 };
        let ms = self.run("hw_tmm_i8", worst_ms(2.0 * (m * n * k) as f64), |cmd| {
            with_encoder(cmd, |enc| {
                dispatch(enc, self.pso("hw_tmm_i8"), &[&ba, &bb, &bc], Some(&d), tmm_groups(m, n), 128)
            })
        })?;
        Ok((bc.as_slice()[..m * n].to_vec(), ms))
    }

    /// `squarings` boolean squarings of the N x N 0/1 matrix `r` (int8 products, then `> 0`), dependent dispatches in
    /// as few command buffers as the worst-case bound allows. (result, GPU ms summed).
    pub fn closure_i8(&self, r: &[u8], n: usize, squarings: usize) -> Result<(Vec<u8>, f64), String> {
        let ra = self.upload(&r.iter().map(|&x| x as i8).collect::<Vec<i8>>())?;
        let c = self.alloc::<i32>(n * n)?;
        let d = Mnk { m: n as u32, n: n as u32, k: n as u32 };
        let nn = (n * n) as u32;
        let per = worst_ms(2.0 * (n as f64).powi(3)) + worst_ms(n as f64 * n as f64);
        let per_buffer = ((budget_target() / per) as usize).max(1);
        let mut ms = 0.0;
        let mut done = 0;
        while done < squarings {
            let now = per_buffer.min(squarings - done);
            ms += self.run("hw_closure_i8", per * now as f64, |cmd| {
                with_encoder(cmd, |enc| {
                    for _ in 0..now {
                        // One encoder runs its dispatches in order, each seeing the previous one's writes.
                        dispatch(enc, self.pso("hw_tmm_i8"), &[&ra, &ra, &c], Some(&d), tmm_groups(n, n), 128);
                        dispatch(enc, self.pso("hw_bool_i32"), &[&c, &ra], Some(&nn), ((n * n).div_ceil(256), 1), 256);
                    }
                })
            })?;
            done += now;
        }
        Ok((ra.as_slice()[..n * n].iter().map(|&x| x as u8).collect(), ms))
    }
}

fn budget_target() -> f64 {
    concorde_gpu::safety::TARGET_MS
}

/// CPU twin of `matmul_f16`/`matmul_i8`: C = A B in f64 (exact for the tests' small integers).
pub fn matmul_twin(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    let mut c = vec![0.0; m * n];
    for i in 0..m {
        for p in 0..k {
            let x = a[i * k + p];
            if x != 0.0 {
                for j in 0..n {
                    c[i * n + j] += x * b[p * n + j];
                }
            }
        }
    }
    c
}

/// Buffers for repeated int8 products (`Mx::repeat_i8`): A, B (N x N, small values) and C.
pub struct Repeat {
    a: GpuBuffer<i8>,
    b: GpuBuffer<i8>,
    c: GpuBuffer<i32>,
    n: usize,
}

impl Mx {
    pub fn repeat_buffers(&self, n: usize) -> Result<Repeat, String> {
        let v: Vec<i8> = (0..n * n).map(|i| (i % 3) as i8 - 1).collect();
        Ok(Repeat { a: self.upload(&v)?, b: self.upload(&v)?, c: self.alloc::<i32>(n * n)?, n })
    }

    /// `reps` int8 products of N x N in one command buffer (bounded like any other). GPU ms.
    pub fn repeat_i8(&self, r: &Repeat, reps: usize) -> Result<f64, String> {
        let n = r.n;
        let d = Mnk { m: n as u32, n: n as u32, k: n as u32 };
        self.run("hw_repeat_i8", worst_ms(2.0 * (n as f64).powi(3)) * reps as f64, |cmd| {
            with_encoder(cmd, |enc| {
                for _ in 0..reps {
                    dispatch(enc, self.pso("hw_tmm_i8"), &[&r.a, &r.b, &r.c], Some(&d), tmm_groups(n, n), 128);
                }
            })
        })
    }
}
