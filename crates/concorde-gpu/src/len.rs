//! Item counts that may live on the GPU, and the dispatch planning that goes with them.
//!
//! Every primitive takes its item count as `impl Into<Len>`:
//!
//! - `Len::Host(n)` (or a plain `usize`): `n` is known when encoding. Grids are sized exactly.
//! - `Len::Device { count, at, capacity }`: the count is `count[at]`, written by an earlier dispatch of the same
//!   batch (e.g. a compaction's `count`). `capacity` is a host-side upper bound used to size buffers and the
//!   number of scan/reduce levels; the real count must be `<= capacity`. Grids are sized on the GPU by a one-thread
//!   planning dispatch (which clamps the count to `capacity`, so no grid outgrows the buffers or the time planned for
//!   them) and launched with indirect dispatch, so no CPU round trip is needed between stages.
//!
//! Lengths are at most 2^31 - 1 items. A count buffer must not be written by the operation that reads it (nor alias
//! any buffer that operation writes); it is read when the dispatch starts, so it may be written by earlier
//! dispatches of the same batch.
//!
//! The same kernels serve both: they read `n` from a `constant uint&` argument that is bound either with
//! `setBytes` (host) or with the count buffer (device).

use crate::context::{CommandBatch, GpuBuffer, MetalContext};
use crate::scratch::Scratch;

/// Number of items an operation processes. See the module docs.
#[derive(Clone, Copy)]
pub enum Len<'a> {
    Host(usize),
    Device { count: &'a GpuBuffer<u32>, at: usize, capacity: usize },
}

impl From<usize> for Len<'_> {
    fn from(n: usize) -> Self {
        Len::Host(n)
    }
}

impl<'a> Len<'a> {
    /// The count is `count[0]` on the GPU; `capacity` bounds it.
    pub fn device(count: &'a GpuBuffer<u32>, capacity: usize) -> Self {
        Len::Device { count, at: 0, capacity }
    }

    /// The count is `count[at]` on the GPU; `capacity` bounds it. `at` must be a multiple of 64 (`at * 4` is
    /// 256-byte aligned) so `constant uint&` bindings satisfy `MTLGPUFamilyMac2` / `Apple Paravirtual device`.
    pub fn device_at(count: &'a GpuBuffer<u32>, at: usize, capacity: usize) -> Self {
        Len::Device { count, at, capacity }
    }

    /// Upper bound on the count: the exact count for `Host`.
    pub fn capacity(&self) -> usize {
        match *self {
            Len::Host(n) => n,
            Len::Device { capacity, .. } => capacity,
        }
    }

    pub fn is_device(&self) -> bool {
        matches!(self, Len::Device { .. })
    }

    /// Checks the length fits `u32` and that the count buffer is big enough.
    pub(crate) fn validate(&self) -> Result<(), String> {
        if self.capacity() > i32::MAX as usize {
            return Err(format!("length {} exceeds the supported maximum of 2^31 - 1 items", self.capacity()));
        }
        if let Len::Device { count, at, .. } = *self
            && count.len() <= at
        {
            return Err(format!("count buffer has {} elements, need index {}", count.len(), at));
        }
        Ok(())
    }

    /// Binds the count as `constant uint&` at buffer `index`.
    pub(crate) fn bind(&self, batch: &CommandBatch, index: usize) {
        match *self {
            Len::Host(n) => batch.set_bytes(index, &(n as u32)),
            Len::Device { count, at, .. } => {
                let byte_offset = at * 4;
                assert!(
                    byte_offset.is_multiple_of(256),
                    "Len::Device constant buffer offset {byte_offset} must be 256-byte aligned"
                );
                batch.set_buffer_offset(index, count, byte_offset);
            }
        }
    }
}

/// Fails unless `buf` holds at least `need` elements.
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
    pub(crate) fn dispatch(&self, batch: &CommandBatch, tg_size: usize) {
        match *self {
            Grid::Direct(groups) => batch.dispatch_threadgroups(groups, tg_size),
            Grid::Indirect { args, at } => batch.dispatch_threadgroups_indirect(args, at, tg_size),
        }
    }
}

/// Number of levels of a `per_group`-ary reduction tree needed for `capacity` items (at least 1): the last level
/// has a single group.
pub(crate) fn levels_for(capacity: usize, per_group: usize) -> usize {
    let (mut levels, mut groups) = (1, capacity.div_ceil(per_group));
    while groups > 1 {
        groups = groups.div_ceil(per_group);
        levels += 1;
    }
    levels
}

/// Words per level in `Chain::args` (512 bytes = two 256-byte `constant`-aligned slots: indirect grid `[groups, 1, 1]`
/// at `+0` and `aux_len` at `+64`), satisfying `MTLGPUFamilyMac2` 256-byte `constant` buffer offset alignment.
const CHAIN_STRIDE: usize = 128;
const CHAIN_AUX_OFF: usize = 64;

/// Grids and lengths of a `per_group`-ary tree: level `l` processes `len(l)` items in `grid(l)` groups, and
/// `len(l + 1)` equals level `l`'s group count. Level 0 is the original length.
pub(crate) struct Chain<'a, 'b> {
    orig: Len<'a>,
    /// Device lengths only: per level `l`, `[groups, 1, 1]` at `l * 128` and `groups * mult` at `l * 128 + 64`,
    /// written by `ops_plan_chain`.
    args: Option<Scratch<'b, u32>>,
    per_group: usize,
    mult: usize,
    /// Capacity of each level's length; exact for Host lengths.
    caps: Vec<usize>,
}

/// Plans `levels` levels over `len`. For Device lengths this encodes one planning dispatch, unless a single group
/// suffices and `mult == 0`. `mult` scales the derived count word of each Device record (`groups * mult`, see
/// `aux_len`), e.g. a histogram length per tile; pass 0 when unused. Host lengths encode nothing.
pub(crate) fn plan_chain<'a, 'b>(
    ctx: &MetalContext,
    batch: &'b CommandBatch,
    len: Len<'a>,
    per_group: usize,
    levels: usize,
    mult: usize,
) -> Result<Chain<'a, 'b>, String> {
    len.validate()?;
    let mut caps = vec![len.capacity()];
    for l in 1..levels {
        caps.push(caps[l - 1].div_ceil(per_group));
    }
    let mut args = None;
    if len.is_device() && (mult > 0 || caps[0].div_ceil(per_group) > 1) {
        let buf = ctx.scratch::<u32>(batch, levels * CHAIN_STRIDE)?;
        batch.bind_pipeline(ctx.pipeline("ops_plan_chain"));
        len.bind(batch, 0);
        batch.set_bytes(1, &[per_group as u32, levels as u32, mult as u32, caps[0] as u32]);
        batch.set_buffer(2, &buf);
        batch.dispatch_threadgroups(1, 1);
        args = Some(buf);
    }
    Ok(Chain { orig: len, args, per_group, mult, caps })
}

impl Chain<'_, '_> {
    /// Length of level `l`.
    pub(crate) fn len(&self, l: usize) -> Len<'_> {
        match (l, &self.args) {
            (0, _) => self.orig,
            (_, None) => Len::Host(self.caps[l]),
            (_, Some(args)) => Len::Device { count: args, at: (l - 1) * CHAIN_STRIDE, capacity: self.caps[l] },
        }
    }

    /// Grid of level `l`: exact for Host lengths, indirect for Device lengths with more than one group possible.
    pub(crate) fn grid(&self, l: usize) -> Grid<'_> {
        let cap_groups = self.caps[l].div_ceil(self.per_group);
        match (&self.args, self.orig.is_device()) {
            (Some(args), true) if cap_groups > 1 => Grid::Indirect { args, at: l * CHAIN_STRIDE },
            (_, true) => Grid::Direct(cap_groups.max(1)),
            _ => Grid::Direct(cap_groups),
        }
    }

    /// `groups(l) * mult` as a length: the item count of a per-group output array (needs `mult > 0`).
    pub(crate) fn aux_len(&self, l: usize) -> Len<'_> {
        let cap = self.caps[l].div_ceil(self.per_group) * self.mult;
        match &self.args {
            Some(args) => Len::Device { count: args, at: l * CHAIN_STRIDE + CHAIN_AUX_OFF, capacity: cap },
            None => Len::Host(cap),
        }
    }
}
