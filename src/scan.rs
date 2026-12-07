//! Reusable 3-level hardware-SIMD GPU exclusive prefix scans (`u32` addition and 16-state DFA).

#![allow(dead_code)]

use crate::bytecode::{SCAN_TG_SIZE, SCAN_U32_BLOCK_ITEMS};
use crate::metal::{CommandBatch, GpuBuffer, MetalContext};

pub const SHADER_SCAN: &str = include_str!("shaders/scan.metal");

pub const SCAN_KERNELS: &[&str] =
    &["scan_u32_blocks", "scan_u32_add_offsets", "scan_dfa_blocks", "scan_dfa_apply_offsets"];

pub struct ScanU32Scratch {
    pub b1: Option<GpuBuffer<u32>>,
    pub s1: Option<GpuBuffer<u32>>,
    pub b2: Option<GpuBuffer<u32>>,
    pub s2: Option<GpuBuffer<u32>>,
    pub b3: Option<GpuBuffer<u32>>,
}

pub struct ScanDfaScratch {
    pub b1: Option<GpuBuffer<u64>>,
    pub s1: Option<GpuBuffer<u64>>,
    pub b2: Option<GpuBuffer<u64>>,
    pub s2: Option<GpuBuffer<u64>>,
    pub b3: Option<GpuBuffer<u64>>,
}

/// Encode a multi-level hardware-SIMD exclusive prefix sum for `n` u32 elements (up to 1B elements).
pub fn encode_scan_u32(
    ctx: &MetalContext,
    batch: &CommandBatch,
    in_buf: &GpuBuffer<u32>,
    out_buf: &GpuBuffer<u32>,
    n: usize,
) -> Result<ScanU32Scratch, String> {
    if n == 0 {
        return Ok(ScanU32Scratch { b1: None, s1: None, b2: None, s2: None, b3: None });
    }
    let n_u32 = n as u32;
    let g1 = n.div_ceil(SCAN_U32_BLOCK_ITEMS);
    let b1 = ctx.alloc_buffer::<u32>(g1)?;

    let pso_blocks = ctx.pipeline("scan_u32_blocks");
    let pso_add = ctx.pipeline("scan_u32_add_offsets");

    batch.bind_pipeline(pso_blocks);
    batch.set_buffer(0, in_buf);
    batch.set_buffer(1, out_buf);
    batch.set_buffer(2, &b1);
    batch.set_bytes(3, &n_u32);
    batch.dispatch_threadgroups(g1, SCAN_TG_SIZE);

    if g1 == 1 {
        return Ok(ScanU32Scratch { b1: Some(b1), s1: None, b2: None, s2: None, b3: None });
    }

    let g1_u32 = g1 as u32;
    let g2 = g1.div_ceil(SCAN_U32_BLOCK_ITEMS);
    let s1 = ctx.alloc_buffer::<u32>(g1)?;
    let b2 = ctx.alloc_buffer::<u32>(g2)?;

    batch.bind_pipeline(pso_blocks);
    batch.set_buffer(0, &b1);
    batch.set_buffer(1, &s1);
    batch.set_buffer(2, &b2);
    batch.set_bytes(3, &g1_u32);
    batch.dispatch_threadgroups(g2, SCAN_TG_SIZE);

    let mut s2_opt = None;
    let mut b3_opt = None;

    if g2 > 1 {
        assert!(g2 <= SCAN_U32_BLOCK_ITEMS, "Input exceeds 3-level GPU scan capacity (>1B elements)");
        let g2_u32 = g2 as u32;
        let s2 = ctx.alloc_buffer::<u32>(g2)?;
        let b3 = ctx.alloc_buffer::<u32>(1)?;

        batch.bind_pipeline(pso_blocks);
        batch.set_buffer(0, &b2);
        batch.set_buffer(1, &s2);
        batch.set_buffer(2, &b3);
        batch.set_bytes(3, &g2_u32);
        batch.dispatch_threadgroups(1, SCAN_TG_SIZE);

        batch.bind_pipeline(pso_add);
        batch.set_buffer(0, &s1);
        batch.set_buffer(1, &s2);
        batch.set_bytes(2, &g1_u32);
        batch.dispatch_threadgroups(g2, SCAN_TG_SIZE);

        s2_opt = Some(s2);
        b3_opt = Some(b3);
    }

    batch.bind_pipeline(pso_add);
    batch.set_buffer(0, out_buf);
    batch.set_buffer(1, &s1);
    batch.set_bytes(2, &n_u32);
    batch.dispatch_threadgroups(g1, SCAN_TG_SIZE);

    Ok(ScanU32Scratch { b1: Some(b1), s1: Some(s1), b2: Some(b2), s2: s2_opt, b3: b3_opt })
}

pub fn scan_u32_total(scratch: &ScanU32Scratch) -> u32 {
    if let Some(ref b3) = scratch.b3 {
        b3.as_slice()[0]
    } else if let Some(ref b2) = scratch.b2 {
        b2.as_slice()[0]
    } else if let Some(ref b1) = scratch.b1 {
        b1.as_slice()[0]
    } else {
        0
    }
}

/// Encode a multi-level associative exclusive scan of 16-state DFA transition maps.
pub fn encode_scan_dfa(
    ctx: &MetalContext,
    batch: &CommandBatch,
    in_buf: &GpuBuffer<u64>,
    out_buf: &GpuBuffer<u64>,
    n: usize,
) -> Result<ScanDfaScratch, String> {
    if n == 0 {
        return Ok(ScanDfaScratch { b1: None, s1: None, b2: None, s2: None, b3: None });
    }
    let n_u32 = n as u32;
    let g1 = n.div_ceil(SCAN_TG_SIZE);
    let b1 = ctx.alloc_buffer::<u64>(g1)?;

    let pso_blocks = ctx.pipeline("scan_dfa_blocks");
    let pso_apply = ctx.pipeline("scan_dfa_apply_offsets");

    batch.bind_pipeline(pso_blocks);
    batch.set_buffer(0, in_buf);
    batch.set_buffer(1, out_buf);
    batch.set_buffer(2, &b1);
    batch.set_bytes(3, &n_u32);
    batch.dispatch_threadgroups(g1, SCAN_TG_SIZE);

    if g1 == 1 {
        return Ok(ScanDfaScratch { b1: Some(b1), s1: None, b2: None, s2: None, b3: None });
    }

    let g1_u32 = g1 as u32;
    let g2 = g1.div_ceil(SCAN_TG_SIZE);
    let s1 = ctx.alloc_buffer::<u64>(g1)?;
    let b2 = ctx.alloc_buffer::<u64>(g2)?;

    batch.bind_pipeline(pso_blocks);
    batch.set_buffer(0, &b1);
    batch.set_buffer(1, &s1);
    batch.set_buffer(2, &b2);
    batch.set_bytes(3, &g1_u32);
    batch.dispatch_threadgroups(g2, SCAN_TG_SIZE);

    let mut s2_opt = None;
    let mut b3_opt = None;

    if g2 > 1 {
        assert!(g2 <= SCAN_TG_SIZE, "Source exceeds 3-level DFA scan capacity (>4GB)");
        let g2_u32 = g2 as u32;
        let s2 = ctx.alloc_buffer::<u64>(g2)?;
        let b3 = ctx.alloc_buffer::<u64>(1)?;

        batch.bind_pipeline(pso_blocks);
        batch.set_buffer(0, &b2);
        batch.set_buffer(1, &s2);
        batch.set_buffer(2, &b3);
        batch.set_bytes(3, &g2_u32);
        batch.dispatch_threadgroups(1, SCAN_TG_SIZE);

        batch.bind_pipeline(pso_apply);
        batch.set_buffer(0, &s1);
        batch.set_buffer(1, &s2);
        batch.set_bytes(2, &g1_u32);
        batch.dispatch_threadgroups(g2, SCAN_TG_SIZE);

        s2_opt = Some(s2);
        b3_opt = Some(b3);
    }

    batch.bind_pipeline(pso_apply);
    batch.set_buffer(0, out_buf);
    batch.set_buffer(1, &s1);
    batch.set_bytes(2, &n_u32);
    batch.dispatch_threadgroups(g1, SCAN_TG_SIZE);

    Ok(ScanDfaScratch { b1: Some(b1), s1: Some(s1), b2: Some(b2), s2: s2_opt, b3: b3_opt })
}
