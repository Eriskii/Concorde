//! Point location on the ray-tracing units: the deepest interval containing each query offset (which header node,
//! item, body or file holds a byte), as closest-hit ray queries against a BVH of the intervals (`shaders/rt.metal`
//! says how intervals become triangles), against the same answer by binary search on the GPU and on the CPU.

use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSArray;
use objc2_metal::{
    MTLAccelerationStructure, MTLAccelerationStructureCommandEncoder, MTLAccelerationStructureGeometryDescriptor,
    MTLAccelerationStructureTriangleGeometryDescriptor, MTLAttributeFormat, MTLCommandBuffer, MTLCommandEncoder,
    MTLComputeCommandEncoder, MTLDevice, MTLPrimitiveAccelerationStructureDescriptor, MTLResourceOptions, MTLSize,
};

use concorde_gpu::GpuBuffer;
use concorde_mk::budget;
use concorde_mk::rig::Rig;

use crate::stddata::Node;

pub const MSL: &str = include_str!("../../shaders/rt.metal");
pub const KERNELS: &[&str] = &["sil_rt_stab", "sil_bs_stab"];

/// Offsets per row of the plane (x = offset mod 2^22, y = offset / 2^22): exact in `f32` with the half added.
pub const ROW_BITS: u32 = 22;
const NONE: u32 = u32::MAX;

/// Nested intervals in pre-order (sorted by `lo`, a parent before its children), with parents.
pub struct Intervals {
    pub lo: Vec<u32>,
    pub hi: Vec<u32>,
    pub depth: Vec<u32>,
    pub parent: Vec<u32>,
}

impl Intervals {
    pub fn from_nodes(nodes: &[Node]) -> Intervals {
        let mut stack: Vec<usize> = vec![];
        let mut iv = Intervals { lo: vec![], hi: vec![], depth: vec![], parent: vec![] };
        for (i, n) in nodes.iter().enumerate() {
            stack.truncate(n.depth as usize);
            iv.parent.push(stack.last().map_or(NONE, |&p| p as u32));
            iv.lo.push(n.lo);
            iv.hi.push(n.hi);
            iv.depth.push(n.depth);
            stack.push(i);
        }
        iv
    }

    pub fn len(&self) -> usize {
        self.lo.len()
    }

    pub fn is_empty(&self) -> bool {
        self.lo.is_empty()
    }

    pub fn max_depth(&self) -> u32 {
        self.depth.iter().copied().max().unwrap_or(0)
    }
}

/// The CPU twin of `sil_bs_stab`: binary search for the last interval starting at or before `x`, then up its parents
/// (at most `climb` steps) to the first that contains `x`. `NONE` when none does, `NONE - 1` if the climb ran out.
pub fn stab_twin(iv: &Intervals, x: u32, climb: u32) -> u32 {
    let (mut a, mut b) = (0usize, iv.len());
    let mut k = 0;
    while k < 32 && a + 1 < b {
        let m = (a + b) / 2;
        if iv.lo[m] <= x {
            a = m;
        } else {
            b = m;
        }
        k += 1;
    }
    let mut v = if !iv.is_empty() && iv.lo[a] <= x { a as u32 } else { NONE };
    for _ in 0..climb {
        if v == NONE {
            return NONE;
        }
        if x < iv.hi[v as usize] {
            return v;
        }
        v = iv.parent[v as usize];
    }
    NONE - 1
}

/// An independent reference for tests: the deepest interval containing `x`, by a scan.
pub fn stab_scan(iv: &Intervals, x: u32) -> u32 {
    let mut best = NONE;
    for i in 0..iv.len() {
        if iv.lo[i] <= x && x < iv.hi[i] && (best == NONE || iv.depth[i] > iv.depth[best as usize]) {
            best = i as u32;
        }
    }
    best
}

/// The triangles of every interval: per row it touches, a rectangle (two triangles) at `z = ztop - depth`.
pub struct Geometry {
    /// `x, y, z` per vertex, three vertices per triangle.
    pub verts: Vec<f32>,
    /// The interval of every triangle.
    pub prim_node: Vec<u32>,
}

pub fn geometry(iv: &Intervals) -> Geometry {
    geometry_rows(iv, 0, u32::MAX)
}

/// The triangles of the rows `row_lo..row_hi` only (an interval crossing rows contributes its part in them).
pub fn geometry_rows(iv: &Intervals, row_lo: u32, row_hi: u32) -> Geometry {
    let ztop = (iv.max_depth() + 1) as f32;
    let w = 1u32 << ROW_BITS;
    let mut g = Geometry { verts: Vec::new(), prim_node: Vec::new() };
    for i in 0..iv.len() {
        let (lo, hi) = (iv.lo[i], iv.hi[i]);
        if hi <= lo {
            continue;
        }
        let z = ztop - iv.depth[i] as f32;
        for row in (lo >> ROW_BITS).max(row_lo)..=((hi - 1) >> ROW_BITS).min(row_hi.saturating_sub(1)) {
            let a = if row == lo >> ROW_BITS { lo & (w - 1) } else { 0 };
            let b = if row == (hi - 1) >> ROW_BITS { ((hi - 1) & (w - 1)) + 1 } else { w };
            let (x0, x1, y0, y1) = (a as f32, b as f32, row as f32, (row + 1) as f32);
            g.verts.extend_from_slice(&[x0, y0, z, x1, y0, z, x1, y1, z, x0, y0, z, x1, y1, z, x0, y1, z]);
            g.prim_node.extend_from_slice(&[i as u32, i as u32]);
        }
    }
    g
}

/// Triangles per row of the plane (to cut the build into acceleration structures of at most `MAX_TRIS` each).
pub fn tris_per_row(iv: &Intervals) -> Vec<usize> {
    let mut rows = vec![0usize; 1 << (32 - ROW_BITS)];
    for i in 0..iv.len() {
        let (lo, hi) = (iv.lo[i], iv.hi[i]);
        if hi > lo {
            for row in lo >> ROW_BITS..=(hi - 1) >> ROW_BITS {
                rows[row as usize] += 2;
            }
        }
    }
    rows
}

/// The most triangles one build takes: its worst case at `BUILD_TRIS_PER_MS` stays under the 50 ms target.
pub const MAX_TRIS: usize = 400_000;

/// Row ranges `lo..hi` of at most `MAX_TRIS` triangles each (a single row over it is an error).
pub fn row_chunks(iv: &Intervals) -> Result<Vec<(u32, u32)>, String> {
    let rows = tris_per_row(iv);
    let mut out = vec![];
    let (mut start, mut acc) = (0usize, 0usize);
    for (r, &t) in rows.iter().enumerate() {
        if t > MAX_TRIS {
            return Err(format!("row {r} alone has {t} triangles, over MAX_TRIS"));
        }
        if acc + t > MAX_TRIS {
            out.push((start as u32, r as u32));
            start = r;
            acc = 0;
        }
        acc += t;
    }
    if acc > 0 {
        out.push((start as u32, rows.len() as u32));
    }
    Ok(out.into_iter().filter(|&(a, b)| rows[a as usize..b as usize].iter().any(|&t| t > 0)).collect())
}

pub type Accel = Retained<ProtocolObject<dyn MTLAccelerationStructure>>;

/// The assumed slowest a BVH build processes triangles (per ms), for its worst case: a tenth of the rate the first
/// small builds measured (`examples/silicon_rt.rs`: 200,008 triangles in 1.81 ms, 110 per us).
pub const BUILD_TRIS_PER_MS: f64 = 11_000.0;
/// The assumed slowest ray rate (rays per ms): what 1,000 rays took with the command buffer's fixed cost included
/// (98-130 per us), so a lower bound of the rate at any size.
pub const RAYS_PER_MS: f64 = 100_000.0;

/// Builds the acceleration structure of `g`; returns it with the build's GPU ns and its size in bytes.
pub fn build(r: &Rig, g: &Geometry) -> Result<(Accel, u64, usize), String> {
    let tris = g.prim_node.len();
    budget::check("BVH build", tris as f64 / BUILD_TRIS_PER_MS)?;
    let dev = r.device();
    let ptr = NonNull::new(g.verts.as_ptr() as *mut std::ffi::c_void).ok_or("no vertices")?;
    // SAFETY: `verts` is plain f32 data of the given length; Metal copies it into the new buffer.
    let vbuf =
        unsafe { dev.newBufferWithBytes_length_options(ptr, g.verts.len() * 4, MTLResourceOptions::StorageModeShared) }
            .ok_or("no vertex buffer")?;
    let tri = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
    tri.setVertexBuffer(Some(&vbuf));
    tri.setVertexStride(12);
    tri.setVertexFormat(MTLAttributeFormat::Float3);
    tri.setTriangleCount(tris);
    tri.setOpaque(true);
    let geo: Retained<MTLAccelerationStructureGeometryDescriptor> = Retained::into_super(tri);
    let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
    desc.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&[geo])));
    let sizes = dev.accelerationStructureSizesWithDescriptor(&desc);
    let accel =
        dev.newAccelerationStructureWithSize(sizes.accelerationStructureSize).ok_or("no acceleration structure")?;
    let scratch = dev
        .newBufferWithLength_options(sizes.buildScratchBufferSize.max(16), MTLResourceOptions::StorageModePrivate)
        .ok_or("no scratch buffer")?;
    let cmd = r.command_buffer()?;
    let enc = cmd.accelerationStructureCommandEncoder().ok_or("no acceleration structure encoder")?;
    enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(&accel, &desc, &scratch, 0);
    enc.endEncoding();
    let ns = super::run(&cmd, "sil_rt_build")?;
    Ok((accel, ns, sizes.accelerationStructureSize))
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RtP {
    n: u32,
    any: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BsP {
    n: u32,
    n_nodes: u32,
    climb: u32,
}

fn dispatch_1d(enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, n: usize) {
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        MTLSize { width: n.div_ceil(256).max(1), height: 1, depth: 1 },
        MTLSize { width: 256, height: 1, depth: 1 },
    );
}

/// Ray queries for the `n` offsets of `q`; returns (GPU ns, the interval of every query). `any`: take the first hit
/// the traversal finds (right only when no two intervals overlap).
pub fn rt_query(
    r: &Rig,
    accel: &Accel,
    prim_node: &GpuBuffer<u32>,
    q: &GpuBuffer<u32>,
    n: usize,
    any: bool,
) -> Result<(u64, Vec<u32>), String> {
    budget::check("ray queries", n as f64 / RAYS_PER_MS)?;
    let out = r.buffer(concorde_mk::rig::Mem::Shared, n.max(1))?;
    let cmd = r.command_buffer()?;
    let enc = cmd.computeCommandEncoder().ok_or("no compute encoder")?;
    enc.setComputePipelineState(r.pso("sil_rt_stab"));
    let p = RtP { n: n as u32, any: any as u32 };
    // SAFETY: resources retained by the command buffer once bound; `p` is plain data.
    unsafe {
        enc.setAccelerationStructure_atBufferIndex(Some(accel), 0);
        enc.setBuffer_offset_atIndex(Some(q.raw()), 0, 1);
        enc.setBuffer_offset_atIndex(Some(prim_node.raw()), 0, 2);
        enc.setBuffer_offset_atIndex(Some(out.raw()), 0, 3);
        enc.setBytes_length_atIndex(NonNull::from(&p).cast(), std::mem::size_of::<RtP>(), 4);
    }
    dispatch_1d(&enc, n);
    enc.endEncoding();
    let ns = super::run(&cmd, "sil_rt_stab")?;
    Ok((ns, out.as_slice()[..n].to_vec()))
}

/// The binary-search kernel over the intervals' columns; returns (GPU ns, the interval of every query).
pub fn bs_query(
    r: &Rig,
    cols: [&GpuBuffer<u32>; 3],
    n_nodes: usize,
    climb: u32,
    q: &GpuBuffer<u32>,
    n: usize,
) -> Result<(u64, Vec<u32>), String> {
    let steps = 32 + 2 * climb as u64 + 1;
    budget::check("binary-search queries", super::mem::loads_ms(n as u64, steps))?;
    let out = r.buffer(concorde_mk::rig::Mem::Shared, n.max(1))?;
    let cmd = r.command_buffer()?;
    let enc = cmd.computeCommandEncoder().ok_or("no compute encoder")?;
    enc.setComputePipelineState(r.pso("sil_bs_stab"));
    let p = BsP { n: n as u32, n_nodes: n_nodes as u32, climb };
    // SAFETY: as above.
    unsafe {
        for (i, c) in cols.iter().enumerate() {
            enc.setBuffer_offset_atIndex(Some(c.raw()), 0, i);
        }
        enc.setBuffer_offset_atIndex(Some(q.raw()), 0, 3);
        enc.setBuffer_offset_atIndex(Some(out.raw()), 0, 4);
        enc.setBytes_length_atIndex(NonNull::from(&p).cast(), std::mem::size_of::<BsP>(), 5);
    }
    dispatch_1d(&enc, n);
    enc.endEncoding();
    let ns = super::run(&cmd, "sil_bs_stab")?;
    Ok((ns, out.as_slice()[..n].to_vec()))
}

/// Compiles this module's kernels into the rig.
pub fn load(r: &mut Rig) -> Result<(), String> {
    r.library("sil_rt", MSL, KERNELS)
}
