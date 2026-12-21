//! Host-only `MetalContext` for platforms without the Metal backend: page-aligned CPU buffers and the CPU twins
//! work; no GPU batch can start. This is the fallback the compiler stages use on Linux until the WebGPU runtime
//! is wired in.

use std::cell::RefCell;
use std::rc::Rc;

pub use crate::buffer::GpuBuffer;
use crate::buffer::RawBuffer;
use crate::device::GpuCaps;
use crate::registry::{LibraryReport, format_report};
use crate::scratch::{BatchLeases, SharedPool};
use crate::LibrarySpec;

const NO_GPU_MSG: &str = "no GPU runtime is available on this host";

/// One-time costs paid when the context is created.
#[derive(Debug, Clone, Copy, Default)]
pub struct StartupReport {
    pub device_ms: f64,
    pub queue_ms: f64,
    pub boot: bool,
}

/// How many batches committed with `commit_notify` may be in flight at once (mirrors the Metal context).
pub const MAX_IN_FLIGHT: usize = 2;

/// A host-only context over page-aligned CPU memory.
pub struct MetalContext {
    pub(crate) pool: SharedPool,
}

/// Opaque pipeline handle for the host fallback (`MetalContext::pipeline` panics before returning one).
pub struct ComputePipeline;

/// A compiled compute pipeline (opaque on hosts without a GPU backend).
pub type Pipeline = ComputePipeline;

/// An open command batch. Host-only contexts cannot begin one.
pub struct CommandBatch {
    pub(crate) leases: RefCell<BatchLeases>,
}

/// A committed batch. Host-only contexts never commit one.
#[must_use = "a committed batch must be waited on before its results are read"]
pub struct PendingBatch;

impl Drop for CommandBatch {
    fn drop(&mut self) {}
}

impl CommandBatch {
    pub fn bind_pipeline(&self, _pso: &ComputePipeline) {}
    pub fn set_buffer<T: Copy>(&self, _index: usize, _buf: &GpuBuffer<T>) {}
    pub fn set_buffer_offset<T: Copy>(&self, _index: usize, _buf: &GpuBuffer<T>, _byte_offset: usize) {}
    pub fn set_bytes<T: Copy>(&self, _index: usize, _val: &T) {}
    pub fn dispatch_count(&self) -> u32 {
        0
    }
    pub fn dispatch_threads(&self, _total: usize, _tg_size: usize) {}
    pub fn dispatch_threadgroups(&self, _num_groups: usize, _tg_size: usize) {}
    pub fn dispatch_threadgroups_indirect(&self, _args: &GpuBuffer<u32>, _at: usize, _tg_size: usize) {}
    pub fn commit(self) -> PendingBatch {
        unreachable!("{NO_GPU_MSG}")
    }
    pub fn commit_notify(self, _done: impl FnOnce() + Send + 'static) -> Result<PendingBatch, String> {
        Err(NO_GPU_MSG.to_string())
    }
    pub fn commit_and_wait(self) -> Result<f64, String> {
        Err(NO_GPU_MSG.to_string())
    }
}

impl PendingBatch {
    pub fn dispatch_count(&self) -> u32 {
        0
    }
    pub fn is_complete(&self) -> bool {
        true
    }
    pub fn wait(self) -> Result<f64, String> {
        Err(NO_GPU_MSG.to_string())
    }
    pub fn wait_spin(self) -> Result<f64, String> {
        Err(NO_GPU_MSG.to_string())
    }
}

impl MetalContext {
    /// Host-only fallback: no GPU device exists on this platform yet.
    pub fn empty() -> Result<Self, String> {
        Ok(Self::host_only())
    }

    /// A context backed by page-aligned CPU memory (see `concorde_cpu::PageBuf`).
    pub fn host_only() -> Self {
        Self { pool: Rc::default() }
    }

    /// False on the host-only fallback.
    #[inline]
    pub fn has_device(&self) -> bool {
        false
    }

    pub fn set_source_salt(&mut self, _salt: Option<String>) {}

    /// Libraries are never compiled on the host-only fallback; registration is accepted and ignored.
    pub fn declare_libraries(&mut self, _specs: &[LibrarySpec]) -> Result<(), String> {
        Ok(())
    }

    pub fn add_library(
        &mut self,
        _lib_label: &str,
        _shader_sources: &[(&str, &str)],
        _kernel_names: &[&str],
    ) -> Result<(), String> {
        Ok(())
    }

    pub fn add_libraries(&mut self, _specs: &[LibrarySpec]) -> Result<(), String> {
        Ok(())
    }

    pub fn prewarm(&self, _kernels: &[&str]) -> Result<(), String> {
        Ok(())
    }

    pub fn prewarm_all(&self) -> Result<(), String> {
        Ok(())
    }

    pub fn has_library(&self, _label: &str) -> bool {
        false
    }

    pub fn libraries(&self) -> Vec<LibraryReport> {
        Vec::new()
    }

    pub fn registration_ms(&self) -> f64 {
        0.0
    }

    pub fn startup(&self) -> StartupReport {
        StartupReport::default()
    }

    pub fn report(&self) -> String {
        format!("CPU host-only (no GPU runtime on this host)\n{}", format_report(&self.libraries()))
    }

    pub fn device_name(&self) -> String {
        "CPU host-only (no GPU runtime on this host)".to_string()
    }

    pub fn has_unified_memory(&self) -> bool {
        false
    }

    pub fn gpu_caps(&self) -> GpuCaps {
        GpuCaps {
            name: self.device_name(),
            recommended_max_working_set_bytes: concorde_cpu::host_memory_bytes(),
            max_buffer_bytes: usize::MAX / 2,
            has_unified_memory: false,
            max_threads_per_threadgroup: 0,
        }
    }

    /// No GPU pipeline exists on the host-only fallback.
    pub fn pipeline(&self, name: &str) -> &Pipeline {
        panic!("{NO_GPU_MSG} (kernel '{name}')")
    }

    /// Workgroup size of the fallback pipeline's kernels (unused: no dispatch can run).
    pub fn pipeline_threads(&self, _pipeline: &Pipeline) -> usize {
        256
    }

    /// Allocates page-aligned host memory of at least `bytes` bytes.
    pub(crate) fn alloc_raw(&self, bytes: usize) -> Result<RawBuffer, String> {
        RawBuffer::alloc_host(bytes)
    }

    pub fn alloc_buffer<T: Copy>(&self, len: usize) -> Result<GpuBuffer<T>, String> {
        let bytes = len.checked_mul(std::mem::size_of::<T>()).ok_or("buffer size overflow")?;
        Ok(GpuBuffer::from_raw(self.alloc_raw(bytes)?, len))
    }

    /// Allocates zero-initialized page-aligned host memory.
    pub fn alloc_zeroed<T: Copy>(&self, len: usize) -> Result<GpuBuffer<T>, String> {
        self.alloc_buffer(len)
    }

    pub fn upload_slice<T: Copy>(&self, data: &[T]) -> Result<GpuBuffer<T>, String> {
        if data.is_empty() {
            return self.alloc_zeroed::<T>(0);
        }
        let byte_len = std::mem::size_of_val(data);
        let raw = self.alloc_raw(byte_len)?;
        // SAFETY: `raw` is fresh memory of at least `byte_len` bytes, disjoint from `data`.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), raw.contents_ptr().cast::<u8>(), byte_len);
        }
        Ok(GpuBuffer::from_raw(raw, data.len()))
    }

    /// Host-only contexts cannot encode GPU work.
    pub fn begin_batch(&self) -> Result<CommandBatch, String> {
        Err(NO_GPU_MSG.to_string())
    }
}
