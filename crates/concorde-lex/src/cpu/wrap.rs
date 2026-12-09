//! Wrapping the CPU lexer's page-aligned memory as Metal buffers without a copy (`newBufferWithBytesNoCopy`).
//!
//! `concorde-gpu` can only wrap file mappings (`map_file`) and its `GpuBuffer` has no public constructor from an
//! existing `MTLBuffer`, so this wraps into raw `MTLBuffer`s. A driver that wants `GpuBuffer`s needs the
//! one-line constructor proposed in the crate report (`GpuBuffer::from_metal_buffer`).

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Arc;

use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};

use super::out::CpuLexOutput;
use super::region::{PageRegion, SrcRegion, page_size, round_up_page};

pub type MetalBuffer = Retained<ProtocolObject<dyn MTLBuffer>>;

/// Wraps `bytes` bytes of `region` starting at `offset` (both multiples of the page size). The Metal buffer keeps
/// the region alive until it is released.
pub fn wrap_range(
    device: &ProtocolObject<dyn MTLDevice>,
    region: &Arc<PageRegion>,
    offset: usize,
    bytes: usize,
) -> Result<MetalBuffer, String> {
    let page = page_size();
    if !offset.is_multiple_of(page) || !bytes.is_multiple_of(page) || bytes == 0 || offset + bytes > region.len() {
        return Err(format!("cannot wrap {bytes} bytes at {offset}: not whole pages inside the region"));
    }
    let keep = region.clone();
    let dealloc = RcBlock::new(move |_p: NonNull<c_void>, _l: usize| {
        let _ = &keep;
    });
    let ptr = NonNull::new(unsafe { region.as_ptr().add(offset) }.cast::<c_void>()).ok_or("null region")?;
    unsafe {
        device.newBufferWithBytesNoCopy_length_options_deallocator(
            ptr,
            bytes,
            MTLResourceOptions::StorageModeShared,
            Some(&dealloc),
        )
    }
    .ok_or_else(|| format!("Metal refused to wrap {bytes} bytes without copying"))
}

/// The CPU lexer's arrays as Metal buffers sharing the CPU output's memory. Each covers the used part of its array
/// rounded up to whole pages, so the GPU only ever sees (and the driver only wires) the data plus page padding.
pub struct MetalTokens {
    pub kind: MetalBuffer,
    pub flags: MetalBuffer,
    pub lo: MetalBuffer,
    pub hi: MetalBuffer,
    pub aux: MetalBuffer,
    pub n_tokens: MetalBuffer,
    pub sym_lo: MetalBuffer,
    pub sym_hi: MetalBuffer,
    pub status: MetalBuffer,
    /// Token capacity of the wrapped buffers: the tokens plus page padding (every array holds at least this many).
    pub token_capacity: usize,
}

impl CpuLexOutput {
    /// Wraps the output as Metal buffers without copying. `device` is the system default device (cheap to get
    /// again with `MTLCreateSystemDefaultDevice` once the first call has returned).
    pub fn wrap_no_copy(&self, device: &ProtocolObject<dyn MTLDevice>) -> Result<MetalTokens, String> {
        let n = self.token_count();
        let syms = self.symbol_count();
        let r = &self.regions;
        let w = |region: &Arc<PageRegion>, off: usize, used: usize| {
            wrap_range(device, region, off, round_up_page(used.max(1)))
        };
        let token_capacity = (round_up_page(n.max(1))).min(round_up_page(n.max(1) * 4) / 4);
        let page = page_size();
        Ok(MetalTokens {
            kind: w(&r.kind, 0, n)?,
            flags: w(&r.flags, 0, n)?,
            lo: w(&r.lo, 0, n * 4)?,
            hi: w(&r.hi, 0, n * 4)?,
            aux: w(&r.aux, 0, n * 4)?,
            n_tokens: w(&r.head, 0, page)?,
            sym_lo: w(&r.sym_lo, 0, syms * 4)?,
            sym_hi: w(&r.sym_hi, 0, syms * 4)?,
            status: w(&r.head, page, page)?,
            token_capacity,
        })
    }
}

impl SrcRegion {
    /// Wraps the source bytes (and their zero padding) as one Metal buffer without copying.
    pub fn wrap_no_copy(&self, device: &ProtocolObject<dyn MTLDevice>) -> Result<MetalBuffer, String> {
        wrap_range(device, self.region(), 0, self.region().len())
    }
}
