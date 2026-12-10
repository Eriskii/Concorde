//! Buffers for a lowering run made ahead of it. The Metal driver makes a buffer resident (wires and maps it for the
//! GPU) when the first command buffer that uses it is submitted, about 4 ms for the 150 MB of tables the std graph
//! needs; a `Reserve` allocates those tables for an upper bound of the node count while the CPU still expands, so
//! the caller can have them made resident early, and `lower_headers_reserved` takes them instead of allocating.
//!
//! Every table goes through one `TyAlloc` in a fixed order (interner, then `Lowered::alloc`), so the reserve is
//! planned by running the same constructors with a recording allocator, and taken back request by request: request
//! `i` gets reserved buffer `i` if it is big enough (every size grows with the node count), else a fresh one.

use crate::interner::{Caps, Interner};
use crate::tables::{Limits, Lowered};
use concorde_gpu::{GpuBuffer, MetalContext};

/// Where the lowering tables come from.
pub(crate) enum TyAlloc<'a> {
    /// Fresh Metal buffers (zero-filled, as `newBufferWithLength` documents).
    Fresh(&'a MetalContext),
    /// Records the byte size of every request; hands out views of one small scratch buffer.
    Plan { sizes: Vec<usize>, scratch: GpuBuffer<u8> },
    /// Takes request `i` from reserved buffer `i`.
    Reserved { ctx: &'a MetalContext, bufs: Vec<Option<GpuBuffer<u8>>>, next: usize, misses: usize },
}

/// Bytes of the scratch buffer a plan hands out (constructors write a few words into their tables).
const PLAN_SCRATCH: usize = 1 << 16;

impl TyAlloc<'_> {
    /// A zero-filled buffer of `len` elements.
    pub(crate) fn buf<T: Copy>(&mut self, len: usize) -> Result<GpuBuffer<T>, String> {
        let bytes = len.checked_mul(std::mem::size_of::<T>()).ok_or("buffer size overflow")?;
        match self {
            TyAlloc::Fresh(ctx) => ctx.alloc_buffer(len),
            TyAlloc::Plan { sizes, scratch } => {
                sizes.push(bytes);
                let mut b = scratch.reinterpret::<T>();
                b.truncate(len);
                Ok(b)
            }
            TyAlloc::Reserved { ctx, bufs, next, misses } => {
                let i = *next;
                *next += 1;
                match bufs.get_mut(i).and_then(|b| b.take_if(|b| b.byte_len() >= bytes)) {
                    Some(b) => {
                        let mut b = b.reinterpret::<T>();
                        b.truncate(len);
                        Ok(b)
                    }
                    None => {
                        *misses += 1;
                        ctx.alloc_buffer(len)
                    }
                }
            }
        }
    }
}

/// The interner and the tables of `lower_headers` for `n` nodes, from `al`.
pub(crate) fn tables(al: &mut TyAlloc<'_>, n: usize, ndefs: usize, lim: Limits, caps: Caps) -> Result<Lowered, String> {
    let interner = Interner::new_in(al, caps)?;
    Lowered::alloc(al, n, ndefs, lim, interner)
}

/// Untouched tables for a lowering run of at most `n_nodes` nodes.
pub struct Reserve {
    bufs: Vec<GpuBuffer<u8>>,
    n_nodes: usize,
}

impl Reserve {
    /// Allocates (does not touch) the tables `lower_headers` makes for `n_nodes` nodes, whose resolver limits were
    /// made for the same count.
    pub fn new(ctx: &MetalContext, n_nodes: usize) -> Result<Reserve, String> {
        let ndefs = concorde_resolve::Limits::for_nodes(n_nodes).defs;
        let mut plan = TyAlloc::Plan { sizes: vec![], scratch: ctx.alloc_buffer(PLAN_SCRATCH)? };
        tables(&mut plan, n_nodes, ndefs, Limits::for_nodes(n_nodes), Caps::for_nodes(n_nodes))?;
        let TyAlloc::Plan { sizes, .. } = plan else { unreachable!() };
        let bufs = sizes.iter().map(|&b| ctx.alloc_buffer::<u8>(b.max(16))).collect::<Result<_, _>>()?;
        Ok(Reserve { bufs, n_nodes })
    }

    /// The reserved buffers (to make them resident).
    pub fn buffers(&self) -> &[GpuBuffer<u8>] {
        &self.bufs
    }

    /// Node count the reserve was made for.
    pub fn n_nodes(&self) -> usize {
        self.n_nodes
    }

    pub(crate) fn into_alloc(self, ctx: &MetalContext) -> TyAlloc<'_> {
        TyAlloc::Reserved { ctx, bufs: self.bufs.into_iter().map(Some).collect(), next: 0, misses: 0 }
    }
}
