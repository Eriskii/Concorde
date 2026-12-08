//! Pure-Rust Apple Metal compute runtime over `objc2-metal`.
//!
//! Uses `MTLResourceStorageModeShared` unified memory buffers on Apple Silicon
//! for zero-copy CPU/GPU access and hardware GPU timestamping.

use std::collections::HashMap;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary, MTLResourceOptions, MTLSize,
};

pub struct MetalContext {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipelines: HashMap<String, Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
}

/// Typed wrapper over a unified-memory `MTLBuffer` (`StorageModeShared`).
pub struct GpuBuffer<T: Copy> {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    len: usize,
    _marker: PhantomData<T>,
}

impl<T: Copy> GpuBuffer<T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn byte_len(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }

    pub fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.raw
    }

    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            return &[];
        }
        let ptr = self.raw.contents().as_ptr() as *const T;
        unsafe { std::slice::from_raw_parts(ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            return &mut [];
        }
        let ptr = self.raw.contents().as_ptr() as *mut T;
        unsafe { std::slice::from_raw_parts_mut(ptr, self.len) }
    }

    pub fn zero(&mut self) {
        if self.len == 0 {
            return;
        }
        let ptr = self.raw.contents().as_ptr() as *mut u8;
        unsafe {
            std::ptr::write_bytes(ptr, 0, self.byte_len());
        }
    }
}

pub struct CommandBatch {
    cmd: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    enc: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
}

impl CommandBatch {
    pub fn bind_pipeline(&self, pso: &ProtocolObject<dyn MTLComputePipelineState>) {
        self.enc.setComputePipelineState(pso);
    }

    pub fn set_buffer<T: Copy>(&self, index: usize, buf: &GpuBuffer<T>) {
        unsafe {
            self.enc.setBuffer_offset_atIndex(Some(buf.raw()), 0, index);
        }
    }

    pub fn set_bytes<T: Copy>(&self, index: usize, val: &T) {
        let ptr = NonNull::from(val).cast::<c_void>();
        unsafe {
            self.enc.setBytes_length_atIndex(ptr, std::mem::size_of::<T>(), index);
        }
    }

    /// Dispatch exact total threads (`threads_per_grid`) with 1D threadgroup size.
    pub fn dispatch_threads(&self, total_threads: usize, tg_size: usize) {
        if total_threads == 0 {
            return;
        }
        let tg = tg_size.min(total_threads).max(1);
        self.enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize { width: total_threads, height: 1, depth: 1 },
            MTLSize { width: tg, height: 1, depth: 1 },
        );
    }

    /// Dispatch exact number of threadgroups (for block scans / threadgroup-cooperative kernels).
    pub fn dispatch_threadgroups(&self, num_groups: usize, tg_size: usize) {
        if num_groups == 0 {
            return;
        }
        self.enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: num_groups, height: 1, depth: 1 },
            MTLSize { width: tg_size, height: 1, depth: 1 },
        );
    }

    /// Commit to GPU, block until completion, and return hardware GPU execution time in milliseconds.
    pub fn commit_and_wait(self) -> Result<f64, String> {
        self.enc.endEncoding();
        self.cmd.commit();
        self.cmd.waitUntilCompleted();
        let start = self.cmd.GPUStartTime();
        let end = self.cmd.GPUEndTime();
        let gpu_ms = if end > start { (end - start) * 1000.0 } else { 0.0 };
        Ok(gpu_ms)
    }
}

impl MetalContext {
    pub fn empty() -> Result<Self, String> {
        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| "No Apple Metal GPU device available".to_string())?;
        let queue = device.newCommandQueue().ok_or_else(|| "Failed to create Metal command queue".to_string())?;
        Ok(Self { device, queue, pipelines: HashMap::new() })
    }

    /// Compile a self-contained MSL library and add its compute pipelines to this context.
    pub fn add_library(
        &mut self,
        lib_label: &str,
        shader_sources: &[(&str, &str)],
        kernel_names: &[&str],
    ) -> Result<(), String> {
        let verbose = std::env::var_os("ERIS_VERBOSE_METAL").is_some();
        let t_lib = std::time::Instant::now();
        let mut combined = String::new();
        for (name, src) in shader_sources {
            combined.push_str(&format!("\n// ===== {} =====\n", name));
            combined.push_str(src);
            combined.push('\n');
        }

        let ns_src = NSString::from_str(&combined);
        let lib = self
            .device
            .newLibraryWithSource_options_error(&ns_src, None)
            .map_err(|e| format!("Metal shader compilation failed ({}):\n{}", lib_label, e.localizedDescription()))?;
        if verbose {
            eprintln!("[metal] library '{}' compiled in {:.1} ms", lib_label, t_lib.elapsed().as_secs_f64() * 1000.0);
        }

        let mut errors = Vec::new();
        let mut ok_count = 0usize;
        for &kname in kernel_names {
            let t_k = std::time::Instant::now();
            if verbose {
                eprint!("[metal]   pipeline '{}' ... ", kname);
                let _ = std::io::Write::flush(&mut std::io::stderr());
            }
            let ns_name = NSString::from_str(kname);
            let Some(func) = lib.newFunctionWithName(&ns_name) else {
                if verbose {
                    eprintln!("NOT FOUND");
                }
                errors.push(format!("  {}: not found in library '{}'", kname, lib_label));
                continue;
            };
            match self.device.newComputePipelineStateWithFunction_error(&func) {
                Ok(pso) => {
                    if verbose {
                        eprintln!("ok ({:.1} ms)", t_k.elapsed().as_secs_f64() * 1000.0);
                    }
                    self.pipelines.insert(kname.to_string(), pso);
                    ok_count += 1;
                }
                Err(e) => {
                    if verbose {
                        eprintln!(
                            "FAIL ({:.1} ms): {}",
                            t_k.elapsed().as_secs_f64() * 1000.0,
                            e.localizedDescription()
                        );
                    }
                    errors.push(format!("  {}: {}", kname, e.localizedDescription()));
                }
            }
        }
        if !errors.is_empty() {
            return Err(format!(
                "Failed to build {} Metal pipeline(s) in '{}' (succeeded: {}):\n{}",
                errors.len(),
                lib_label,
                ok_count,
                errors.join("\n")
            ));
        }
        Ok(())
    }

    pub fn new(shader_sources: &[(&str, &str)], kernel_names: &[&str]) -> Result<Self, String> {
        let mut ctx = Self::empty()?;
        ctx.add_library("default", shader_sources, kernel_names)?;
        Ok(ctx)
    }

    pub fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    pub fn has_unified_memory(&self) -> bool {
        self.device.hasUnifiedMemory()
    }

    pub fn max_buffer_mb(&self) -> u64 {
        (self.device.maxBufferLength() as u64) / (1024 * 1024)
    }

    pub fn has_pipeline(&self, name: &str) -> bool {
        self.pipelines.contains_key(name)
    }

    pub fn pipeline(&self, name: &str) -> &ProtocolObject<dyn MTLComputePipelineState> {
        self.pipelines.get(name).unwrap_or_else(|| panic!("Missing Metal pipeline '{}'", name))
    }

    pub fn alloc_buffer<T: Copy>(&self, len: usize) -> Result<GpuBuffer<T>, String> {
        let alloc_bytes = (len * std::mem::size_of::<T>()).max(16);
        let raw = self
            .device
            .newBufferWithLength_options(alloc_bytes, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| format!("Metal failed to allocate {} bytes", alloc_bytes))?;
        Ok(GpuBuffer { raw, len, _marker: PhantomData })
    }

    pub fn alloc_zeroed<T: Copy>(&self, len: usize) -> Result<GpuBuffer<T>, String> {
        let mut buf = self.alloc_buffer::<T>(len)?;
        buf.zero();
        Ok(buf)
    }

    pub fn upload_slice<T: Copy>(&self, data: &[T]) -> Result<GpuBuffer<T>, String> {
        if data.is_empty() {
            return self.alloc_zeroed::<T>(0);
        }
        let byte_len = std::mem::size_of_val(data);
        let ptr = NonNull::new(data.as_ptr() as *mut c_void).unwrap();
        let raw = unsafe {
            self.device.newBufferWithBytes_length_options(ptr, byte_len, MTLResourceOptions::StorageModeShared)
        }
        .ok_or_else(|| format!("Metal failed to upload {} bytes", byte_len))?;
        Ok(GpuBuffer { raw, len: data.len(), _marker: PhantomData })
    }

    pub fn begin_batch(&self) -> Result<CommandBatch, String> {
        let cmd = self.queue.commandBuffer().ok_or_else(|| "Failed to allocate Metal command buffer".to_string())?;
        let enc =
            cmd.computeCommandEncoder().ok_or_else(|| "Failed to create Metal compute command encoder".to_string())?;
        Ok(CommandBatch { cmd, enc })
    }
}
