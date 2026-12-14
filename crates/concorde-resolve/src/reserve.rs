//! The resolver's tables whose sizes come from the work-list limits, made ahead of the resolution. The Metal driver
//! makes a buffer resident (wires and maps it for the GPU) when the first command buffer that uses it is submitted:
//! about 2 ms for these tables on the std graph, paid by the resolver's first command buffer. A `Reserve` allocates
//! them for an upper bound of the node count while the CPU still works (`concorde-front` makes them resident during
//! the bodies), and `resolve_headers_reserved` takes them instead of allocating.
//!
//! Every table is requested through `tables` in one fixed order, so a reserve is that function run once with fresh
//! buffers recorded, and taken back request by request: request `i` gets reserved buffer `i` if it is big enough (every
//! size grows with the limits), else a fresh one. Fresh Metal buffers are zero-filled; a reserved buffer is untouched
//! (making it resident copies its first word onto itself), so it is too.

use crate::tables::Limits;
use concorde_gpu::{GpuBuffer, MetalContext};

/// The limit-sized tables of a resolution (the static inputs and the per-crate words aside).
pub(crate) struct Tables {
    pub inode: GpuBuffer<u32>,
    pub pnode: GpuBuffer<u32>,
    pub iflags: GpuBuffer<u32>,
    pub ipar: GpuBuffer<u32>,
    pub s_def: GpuBuffer<u32>,
    pub s_imp: GpuBuffer<u32>,
    pub s_ent: GpuBuffer<u32>,
    pub dnode: GpuBuffer<u32>,
    pub dinfo: GpuBuffer<[u32; 4]>,
    pub d0: GpuBuffer<[u32; 4]>,
    pub d1: GpuBuffer<[u32; 4]>,
    pub dvis: GpuBuffer<u32>,
    pub s_cont: GpuBuffer<u32>,
    pub cont_def: GpuBuffer<u32>,
    pub cinfo: GpuBuffer<[u32; 4]>,
    pub ekey: GpuBuffer<u64>,
    pub eperm: GpuBuffer<u32>,
    pub pre_val: GpuBuffer<u32>,
    pub pre_vis: GpuBuffer<u32>,
    pub eval: GpuBuffer<u32>,
    pub evis: GpuBuffer<u32>,
    pub epos: GpuBuffer<u32>,
    pub seg: GpuBuffer<[u32; 2]>,
    pub gkey: GpuBuffer<u64>,
    pub gval: GpuBuffer<u32>,
    pub glob0: GpuBuffer<[u32; 4]>,
    pub gtarget: GpuBuffer<u32>,
    pub gseg: GpuBuffer<[u32; 2]>,
    pub gp_of_imp: GpuBuffer<u32>,
    pub imp_item: GpuBuffer<u32>,
    pub s_seg: GpuBuffer<u32>,
    pub s_glob: GpuBuffer<u32>,
    pub segw: GpuBuffer<u32>,
    pub imp0: GpuBuffer<[u32; 4]>,
    pub imp1: GpuBuffer<[u32; 4]>,
    pub imp2: GpuBuffer<[u32; 4]>,
    pub istate: GpuBuffer<u32>,
    pub pres: GpuBuffer<u32>,
    pub pflags: GpuBuffer<u32>,
}

/// Where the tables come from.
enum Source<'a> {
    Fresh(&'a MetalContext),
    /// Fresh, and each recorded (for a `Reserve`).
    Record(&'a MetalContext, Vec<GpuBuffer<u8>>),
    /// Request `i` from reserved buffer `i` if it is big enough.
    Reserved(&'a MetalContext, std::vec::IntoIter<GpuBuffer<u8>>),
}

impl Source<'_> {
    /// A buffer of `len` elements (at least one), zero-filled.
    fn buf<T: Copy>(&mut self, len: usize) -> Result<GpuBuffer<T>, String> {
        let len = len.max(1);
        let bytes = len.checked_mul(std::mem::size_of::<T>()).ok_or("buffer size overflow")?;
        match self {
            Source::Fresh(ctx) => ctx.alloc_buffer(len),
            Source::Record(ctx, out) => {
                let b = ctx.alloc_buffer::<T>(len)?;
                out.push(b.reinterpret::<u8>());
                Ok(b)
            }
            Source::Reserved(ctx, bufs) => match bufs.next().filter(|b| b.byte_len() >= bytes) {
                Some(b) => {
                    let mut b = b.reinterpret::<T>();
                    b.truncate(len);
                    Ok(b)
                }
                None => ctx.alloc_buffer(len),
            },
        }
    }
}

/// The tables for limits `lim` and `nc` crates, taken from `reserve` where they fit.
pub(crate) fn tables(ctx: &MetalContext, lim: Limits, nc: usize, reserve: Option<Reserve>) -> Result<Tables, String> {
    let mut src = match reserve {
        Some(r) => Source::Reserved(ctx, r.bufs.into_iter()),
        None => Source::Fresh(ctx),
    };
    make(&mut src, lim, nc)
}

fn make(s: &mut Source<'_>, lim: Limits, nc: usize) -> Result<Tables, String> {
    let imports_total = lim.imports + nc;
    Ok(Tables {
        inode: s.buf(lim.items)?,
        pnode: s.buf(lim.paths)?,
        iflags: s.buf(lim.items)?,
        ipar: s.buf(lim.items)?,
        s_def: s.buf(lim.items)?,
        s_imp: s.buf(lim.items)?,
        s_ent: s.buf(lim.items)?,
        dnode: s.buf(lim.defs)?,
        dinfo: s.buf(lim.defs)?,
        d0: s.buf(lim.defs)?,
        d1: s.buf(lim.defs)?,
        dvis: s.buf(lim.defs)?,
        s_cont: s.buf(lim.defs)?,
        cont_def: s.buf(lim.conts)?,
        cinfo: s.buf(lim.conts)?,
        ekey: s.buf(lim.entries)?,
        eperm: s.buf(lim.entries)?,
        pre_val: s.buf(lim.entries)?,
        pre_vis: s.buf(lim.entries)?,
        eval: s.buf(lim.entries)?,
        evis: s.buf(lim.entries)?,
        epos: s.buf(lim.entries)?,
        seg: s.buf(lim.conts)?,
        gkey: s.buf(lim.imports)?,
        gval: s.buf(lim.imports)?,
        glob0: s.buf(lim.imports)?,
        gtarget: s.buf(lim.imports)?,
        gseg: s.buf(lim.conts)?,
        gp_of_imp: s.buf(imports_total)?,
        imp_item: s.buf(lim.imports)?,
        s_seg: s.buf(lim.imports)?,
        s_glob: s.buf(lim.imports)?,
        segw: s.buf(nc * 4 + lim.imports * 8 + 64)?,
        imp0: s.buf(imports_total)?,
        imp1: s.buf(imports_total)?,
        imp2: s.buf(imports_total)?,
        istate: s.buf(imports_total)?,
        pres: s.buf(lim.paths)?,
        pflags: s.buf(lim.paths)?,
    })
}

/// Untouched limit-sized tables for a resolution of at most `n_nodes` arena nodes and `n_crates` crates.
pub struct Reserve {
    bufs: Vec<GpuBuffer<u8>>,
}

impl Reserve {
    pub fn new(ctx: &MetalContext, n_nodes: usize, n_crates: usize) -> Result<Reserve, String> {
        let mut src = Source::Record(ctx, vec![]);
        make(&mut src, Limits::for_nodes(n_nodes), n_crates)?;
        let Source::Record(_, bufs) = src else { unreachable!() };
        Ok(Reserve { bufs })
    }

    /// The reserved buffers (to make them resident).
    pub fn buffers(&self) -> &[GpuBuffer<u8>] {
        &self.bufs
    }
}
