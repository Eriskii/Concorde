//! GPU-resident item counts and the dispatch planner. Mirrors `concorde-gpu::len`, with grids and counts in separate
//! buffers because WebGPU rejects a buffer bound as both INDIRECT and STORAGE in one dispatch.

use crate::buffer::GpuBuffer;
use crate::context::{CommandBatch, WebGpuContext};

/// Number of items an operation processes.
#[derive(Clone, Copy)]
pub enum Len<'a> {
    /// Count known on the host at encode time.
    Host(usize),
    /// Count is `count[at]` on the GPU, written by an earlier dispatch in the same batch; `capacity` bounds it.
    Device { count: &'a GpuBuffer<u32>, at: usize, capacity: usize },
}

impl From<usize> for Len<'_> {
    fn from(n: usize) -> Self {
        Len::Host(n)
    }
}

impl<'a> Len<'a> {
    pub fn device(count: &'a GpuBuffer<u32>, capacity: usize) -> Self {
        Len::Device { count, at: 0, capacity }
    }

    /// `at` must be a multiple of 64 so `at * 4` is 256-byte aligned (WebGPU's storage binding alignment).
    pub fn device_at(count: &'a GpuBuffer<u32>, at: usize, capacity: usize) -> Self {
        Len::Device { count, at, capacity }
    }

    pub fn capacity(&self) -> usize {
        match *self {
            Len::Host(n) => n,
            Len::Device { capacity, .. } => capacity,
        }
    }

    pub fn is_device(&self) -> bool {
        matches!(self, Len::Device { .. })
    }

    pub(crate) fn validate(&self) -> Result<(), String> {
        if self.capacity() > i32::MAX as usize {
            return Err(format!("length {} exceeds the supported maximum of 2^31 - 1 items", self.capacity()));
        }
        if let Len::Device { count, at, .. } = *self {
            if count.len() <= at {
                return Err(format!("count buffer has {} elements, need index {}", count.len(), at));
            }
            assert!((at * 4) % 256 == 0, "Len::Device binding offset {} must be 256-byte aligned", at * 4);
        }
        Ok(())
    }

    /// Binds the count as a read-only storage buffer at slot `index`.
    pub(crate) fn bind(&self, batch: &CommandBatch, index: usize) {
        match *self {
            Len::Host(n) => batch.set_bytes(index, &(n as u32)),
            Len::Device { count, at, .. } => {
                batch.set_buffer_offset(index, count, at * 4);
            }
        }
    }
}

pub(crate) fn need_len<T: Copy>(what: &str, buf: &GpuBuffer<T>, need: usize) -> Result<(), String> {
    if buf.len() < need {
        return Err(format!("{what}: buffer has {} elements, need {need}", buf.len()));
    }
    Ok(())
}

/// A threadgroup count for one dispatch.
#[derive(Clone, Copy)]
pub(crate) enum Grid<'c> {
    Direct(usize),
    Indirect { args: &'c GpuBuffer<u32>, at: usize },
}

impl Grid<'_> {
    pub(crate) fn dispatch(&self, batch: &CommandBatch, tg_size: usize) -> Result<(), String> {
        match *self {
            Grid::Direct(groups) => batch.dispatch_threadgroups(groups, tg_size),
            Grid::Indirect { args, at } => batch.dispatch_threadgroups_indirect(args, at, tg_size),
        }
    }
}

pub(crate) fn levels_for(capacity: usize, per_group: usize) -> usize {
    let (mut levels, mut groups) = (1, capacity.div_ceil(per_group));
    while groups > 1 {
        groups = groups.div_ceil(per_group);
        levels += 1;
    }
    levels
}

const CHAIN_STRIDE: usize = 128;
const CHAIN_AUX_OFF: usize = 64;

/// Grids and lengths of a `per_group`-ary tree. `grids` is only used for indirect dispatch; `counts` holds each
/// level's item count at `l * 128` and `groups(l) * mult` at `l * 128 + 64`.
pub(crate) struct Chain<'a> {
    orig: Len<'a>,
    grids: Option<GpuBuffer<u32>>,
    counts: Option<GpuBuffer<u32>>,
    per_group: usize,
    mult: usize,
    caps: Vec<usize>,
}

pub(crate) fn plan_chain<'a>(
    ctx: &WebGpuContext,
    batch: &CommandBatch,
    len: Len<'a>,
    per_group: usize,
    levels: usize,
    mult: usize,
) -> Result<Chain<'a>, String> {
    len.validate()?;
    let mut caps = vec![len.capacity()];
    for l in 1..levels {
        caps.push(caps[l - 1].div_ceil(per_group));
    }
    let mut grids = None;
    let mut counts = None;
    if len.is_device() && (mult > 0 || caps[0].div_ceil(per_group) > 1) {
        let grid_buf = ctx.alloc_buffer_with_usage::<u32>(levels * CHAIN_STRIDE, wgpu::BufferUsages::INDIRECT)?;
        let count_buf = ctx.alloc_buffer::<u32>(levels * CHAIN_STRIDE)?;
        let pso = ctx.pipeline("ops_plan_chain")?;
        batch.bind_pipeline(pso);
        len.bind(batch, 0);
        batch.set_bytes(1, &[per_group as u32, levels as u32, mult as u32, caps[0] as u32]);
        batch.set_buffer(2, &grid_buf);
        batch.set_buffer(3, &count_buf);
        batch.dispatch_threadgroups(1, 1)?;
        grids = Some(grid_buf);
        counts = Some(count_buf);
    }
    Ok(Chain { orig: len, grids, counts, per_group, mult, caps })
}

impl Chain<'_> {
    pub(crate) fn len(&self, l: usize) -> Len<'_> {
        match (l, &self.counts) {
            (0, _) => self.orig,
            (_, None) => Len::Host(self.caps[l]),
            (_, Some(counts)) => Len::Device { count: counts, at: (l - 1) * CHAIN_STRIDE, capacity: self.caps[l] },
        }
    }

    pub(crate) fn grid(&self, l: usize) -> Grid<'_> {
        let cap_groups = self.caps[l].div_ceil(self.per_group);
        match (&self.grids, self.orig.is_device()) {
            (Some(args), true) if cap_groups > 1 => Grid::Indirect { args, at: l * CHAIN_STRIDE },
            (_, true) => Grid::Direct(cap_groups.max(1)),
            _ => Grid::Direct(cap_groups),
        }
    }

    pub(crate) fn aux_len(&self, l: usize) -> Len<'_> {
        let cap = self.caps[l].div_ceil(self.per_group) * self.mult;
        match &self.counts {
            Some(counts) => Len::Device { count: counts, at: l * CHAIN_STRIDE + CHAIN_AUX_OFF, capacity: cap },
            None => Len::Host(cap),
        }
    }
}
