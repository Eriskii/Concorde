//! WebGPU compute runtime (WGSL) over `wgpu`.
//!
//! Mirrors the shape of `concorde-gpu`'s Metal context: a context owns the device/queue and lazily built pipelines,
//! a `CommandBatch` records dispatches in one compute pass, and primitives encode into it with host or GPU-resident
//! item counts. Differences imposed by WebGPU are documented on the affected methods:
//!
//! - No unified memory: buffers are read/written through `upload_slice` / `write_buffer` / `read_buffer`.
//! - All kernel parameters are storage-buffer bindings (there is no `setBytes`); small host parameters are staged in
//!   a per-batch arena of 256-byte-aligned slots.
//! - Storage-buffer binding offsets must be multiples of `min_storage_buffer_offset_alignment` (256 bytes).
//! - A buffer cannot be bound as both INDIRECT and STORAGE in the same dispatch, and an exclusive usage
//!   (write storage) cannot share a dispatch with another binding of the same buffer. The planner therefore writes
//!   grids and counts into two buffers, and in-place scan uses a dedicated one-binding kernel.
//! - Bindings are consumed by each dispatch: bind a pipeline and all its buffer slots before every dispatch.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::buffer::GpuBuffer;

/// A lazily built compute pipeline and its default bind group layout.
pub struct PipelineEntry {
    pub(crate) name: String,
    pub(crate) pipeline: wgpu::ComputePipeline,
    pub(crate) layout: wgpu::BindGroupLayout,
    /// True for dynamically registered stage kernels that address buffers through a byte-offset table at
    /// `@binding(31)` (`wgpu_off`), allowing non-32-byte-aligned Metal storage buffer offsets.
    pub(crate) offset_table: bool,
    /// Bitset of `@binding(n)` storage declarations that are `read_write` (the host bridge fetches only these back).
    pub(crate) writable: u64,
}

impl PipelineEntry {
    /// Binding slots this pipeline may write (`storage, read_write`), one bit per `@binding(n)`.
    pub fn writable_bindings(&self) -> u64 {
        self.writable
    }
}

/// Bitset of storage bindings declared `read_write` (or anything other than plain `read`).
fn parse_writable_bindings(source: &str) -> u64 {
    const MARK: &str = "@group(0) @binding(";
    let mut mask = 0u64;
    let mut saw = false;
    for part in source.split(MARK).skip(1) {
        let Some(close) = part.find(')') else { continue };
        let Ok(slot) = part[..close].trim().parse::<u32>() else { continue };
        let tail = &part[close + 1..];
        let Some(pos) = tail.find("var<storage,") else { continue };
        saw = true;
        let after = tail[pos + "var<storage,".len()..].trim_start();
        let access = after.split(|c: char| c.is_whitespace() || c == ',' || c == '>' || c == '{').next().unwrap_or("");
        if access != "read" && slot < 64 {
            mask |= 1u64 << slot;
        }
    }
    if saw { mask } else { u64::MAX }
}

fn compile_pipeline(
    device: &wgpu::Device,
    name: &str,
    source: &str,
    offset_table: bool,
) -> Result<PipelineEntry, String> {
    let writable = parse_writable_bindings(source);
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(name),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(name),
        layout: None,
        module: &module,
        entry_point: Some(name),
        compilation_options: Default::default(),
        cache: None,
    });
    if let Some(err) = pollster::block_on(scope.pop()) {
        return Err(format!("failed to build WebGPU kernel '{name}': {err}"));
    }
    let layout = pipeline.get_bind_group_layout(0);
    Ok(PipelineEntry { name: name.to_string(), pipeline, layout, offset_table, writable })
}

/// A Send + Sync handle for copying a WebGPU buffer back into host memory outside a batch (lazy host sync).
#[derive(Clone)]
pub struct ReadbackHandle {
    device: wgpu::Device,
    queue: wgpu::Queue,
    buffer: wgpu::Buffer,
    len: usize,
}

impl ReadbackHandle {
    /// Copies the whole buffer into `dst` (at most `dst.len()` bytes) and blocks until the copy is visible.
    pub fn read_into(&self, dst: &mut [u8]) -> Result<(), String> {
        let n = self.len.min(dst.len());
        if n == 0 {
            return Ok(());
        }
        let padded = align_up(n as u64, 4);
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("concorde-webgpu lazy readback"),
            size: padded,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder =
            self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("lazy readback") });
        encoder.copy_buffer_to_buffer(&self.buffer, 0, &staging, 0, n as u64);
        self.queue.submit(Some(encoder.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("device poll failed: {e:?}"))?;
        rx.recv()
            .map_err(|_| "buffer map callback dropped".to_string())?
            .map_err(|e| format!("buffer map failed: {e:?}"))?;
        let mapped = slice.get_mapped_range().map_err(|e| format!("mapped range failed: {e:?}"))?;
        dst[..n].copy_from_slice(&mapped[..n]);
        drop(mapped);
        staging.unmap();
        Ok(())
    }
}

/// A WebGPU device, queue, and pipeline cache.
pub struct WebGpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    limits: wgpu::Limits,
    adapter_name: String,
    pipelines: RefCell<HashMap<String, Rc<PipelineEntry>>>,
    /// WGSL sources registered by compiler-stage crates, keyed by kernel name.
    sources: RefCell<HashMap<String, String>>,
}

pub(crate) const COPY_USAGE: wgpu::BufferUsages =
    wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_SRC).union(wgpu::BufferUsages::COPY_DST);

const ARENA_CHUNK_BYTES: u64 = 64 * 1024;

fn align_up(value: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    (value + align - 1) & !(align - 1)
}

fn padded_size<T>(len: usize) -> Result<u64, String> {
    let bytes = len.checked_mul(std::mem::size_of::<T>()).ok_or("buffer size overflow")?;
    Ok(align_up((bytes as u64).max(16), 4))
}

fn adapter_candidates(instance: &wgpu::Instance) -> Vec<wgpu::Adapter> {
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
    if std::env::var_os("CONCORDE_WGPU_LIST").is_some() {
        for (i, a) in adapters.iter().enumerate() {
            let info = a.get_info();
            eprintln!("[wgpu] adapter {i}: {} ({:?}, {:?})", info.name, info.backend, info.device_type);
        }
    }
    adapters
}

/// Picks a WebGPU adapter. `CONCORDE_WGPU_ADAPTER_INDEX` selects by enumeration index;
/// `CONCORDE_WGPU_ADAPTER_TYPE` selects `integrated`/`discrete`/`virtual`/`cpu`/`other`; and
/// `CONCORDE_WGPU_ADAPTER` (or `WGPU_ADAPTER_NAME`) matches a case-insensitive substring of the adapter name
/// (the keywords `integrated`, `discrete`, `cpu` are treated as device types). Without any selector, asks for
/// a high-performance adapter as before. Vulkan adapters are preferred when several match.
fn select_adapter(instance: &wgpu::Instance) -> Result<wgpu::Adapter, String> {
    let idx = std::env::var("CONCORDE_WGPU_ADAPTER_INDEX").ok().and_then(|s| s.trim().parse::<usize>().ok());
    let mut name = std::env::var("CONCORDE_WGPU_ADAPTER")
        .ok()
        .or_else(|| std::env::var("WGPU_ADAPTER_NAME").ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let mut kind = std::env::var("CONCORDE_WGPU_ADAPTER_TYPE").ok().map(|s| s.trim().to_ascii_lowercase());
    if let Some(n) = &name {
        let lower = n.to_ascii_lowercase();
        if matches!(lower.as_str(), "integrated" | "discrete" | "virtual" | "cpu" | "other") {
            if kind.is_none() {
                kind = Some(lower);
            }
            name = None;
        }
    }
    if idx.is_none() && name.is_none() && kind.is_none() {
        let pref = std::env::var("CONCORDE_WGPU_POWER_PREF")
            .or_else(|_| std::env::var("WGPU_POWER_PREF"))
            .unwrap_or_default();
        let power_preference = if matches!(pref.to_ascii_lowercase().as_str(), "low" | "low-power" | "lowpower") {
            wgpu::PowerPreference::LowPower
        } else {
            wgpu::PowerPreference::HighPerformance
        };
        return pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .map_err(|e| format!("no WebGPU adapter: {e}"));
    }
    let adapters = adapter_candidates(instance);
    if let Some(i) = idx {
        let n_adapters = adapters.len();
        return adapters.into_iter().nth(i).ok_or_else(|| {
            format!("CONCORDE_WGPU_ADAPTER_INDEX={i} out of range ({n_adapters} adapters)")
        });
    }
    let info_list = |ads: &[wgpu::Adapter]| -> String {
        ads.iter()
            .map(|a| {
                let i = a.get_info();
                format!("{} [{:?}, {:?}]", i.name, i.backend, i.device_type)
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mut matched: Vec<wgpu::Adapter> = adapters
        .into_iter()
        .filter(|a| {
            let info = a.get_info();
            let type_ok = match kind.as_deref() {
                None => true,
                Some("integrated") => info.device_type == wgpu::DeviceType::IntegratedGpu,
                Some("discrete") => info.device_type == wgpu::DeviceType::DiscreteGpu,
                Some("virtual") => info.device_type == wgpu::DeviceType::VirtualGpu,
                Some("cpu") => info.device_type == wgpu::DeviceType::Cpu,
                Some("other") => info.device_type == wgpu::DeviceType::Other,
                Some(_) => false,
            };
            let name_ok = match name.as_deref() {
                None => true,
                Some(n) => info.name.to_ascii_lowercase().contains(&n.to_ascii_lowercase()),
            };
            type_ok && name_ok
        })
        .collect();
    if matched.is_empty() {
        let all = adapter_candidates(instance);
        return Err(format!(
            "no WebGPU adapter matches selector {:?}/{:?}; available: {}",
            name,
            kind,
            info_list(&all)
        ));
    }
    // Prefer Vulkan when a name/type can match multiple backends (e.g. Vulkan and GL).
    matched.sort_by_key(|a| match a.get_info().backend {
        wgpu::Backend::Vulkan => 0u8,
        wgpu::Backend::Metal => 0,
        _ => 1,
    });
    Ok(matched.swap_remove(0))
}

impl WebGpuContext {
    /// Creates a WebGPU device on the best available adapter (Metal on Apple Silicon, Vulkan/DX12 elsewhere).
    /// See [`select_adapter`] for the adapter-selection environment variables.
    pub fn new() -> Result<Self, String> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        // WebGPU compute needs Vulkan/Metal/DX12; initializing the GL/EGL backend on Linux is slow and can hang
        // under the Xe driver, and GL has no compute stage for these kernels anyway.
        desc.backends = wgpu::Backends::PRIMARY;
        let instance = wgpu::Instance::new(desc);
        let adapter = select_adapter(&instance)?;
        let adapter_name = {
            let info = adapter.get_info();
            format!("{} ({:?})", info.name, info.backend)
        };
        if std::env::var_os("CONCORDE_WGPU_TRACE").is_some() {
            eprintln!("[wgpu] using {adapter_name}");
        }
        let required_limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("concorde-webgpu"),
            required_limits,
            ..Default::default()
        }))
        .map_err(|e| format!("failed to create WebGPU device: {e}"))?;
        let limits = device.limits();
        Ok(Self {
            device,
            queue,
            limits,
            adapter_name,
            pipelines: RefCell::new(HashMap::new()),
            sources: RefCell::new(HashMap::new()),
        })
    }

    /// Registers WGSL source for kernel `name` (compiler-stage ports call this from `register`).
    pub fn register_source(&self, name: &str, source: String) {
        self.sources.borrow_mut().insert(name.to_string(), source);
    }

    /// Whether a kernel source (static or registered) is known.
    pub fn has_source(&self, name: &str) -> bool {
        crate::shaders::kernel_source(name).is_some() || self.sources.borrow().contains_key(name)
    }

    pub fn device_name(&self) -> &str {
        &self.adapter_name
    }

    pub fn limits(&self) -> &wgpu::Limits {
        &self.limits
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Returns the cached pipeline for `name`, compiling its WGSL module on first use.
    pub fn pipeline(&self, name: &str) -> Result<Rc<PipelineEntry>, String> {
        if let Some(entry) = self.pipelines.borrow().get(name) {
            return Ok(entry.clone());
        }
        let owned;
        let mut offset_table = false;
        let source = if let Some(s) = crate::shaders::kernel_source(name) {
            s
        } else {
            owned = self
                .sources
                .borrow()
                .get(name)
                .cloned()
                .ok_or_else(|| format!("unknown WebGPU kernel '{name}'"))?;
            offset_table = owned.contains("wgpu_off");
            &owned
        };
        let entry = Rc::new(compile_pipeline(&self.device, name, source, offset_table)?);
        self.pipelines.borrow_mut().insert(name.to_string(), entry.clone());
        Ok(entry)
    }

    /// Builds every registered kernel now, returning the first compile error.
    pub fn prewarm_all(&self) -> Result<(), String> {
        let mut names: Vec<String> = crate::shaders::ALL_KERNELS.iter().map(|s| s.to_string()).collect();
        names.extend(self.sources.borrow().keys().cloned());
        self.prewarm_names(&names)
    }

    /// Builds the named kernels now.
    pub fn prewarm(&self, names: &[&str]) -> Result<(), String> {
        self.prewarm_names(&names.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    }

    /// Compiles missing WGSL kernels on several threads (wgpu error scopes are per thread). This turns the serial
    /// first-use shader compiles of a command buffer into a parallel prewarm while the compiler's CPU stages run.
    fn prewarm_names(&self, names: &[String]) -> Result<(), String> {
        let mut todo: Vec<(String, String, bool)> = Vec::new();
        {
            let cached = self.pipelines.borrow();
            let sources = self.sources.borrow();
            for name in names {
                if cached.contains_key(name) {
                    continue;
                }
                let (source, offset_table) = if let Some(s) = crate::shaders::kernel_source(name) {
                    (s.to_string(), false)
                } else if let Some(s) = sources.get(name) {
                    (s.clone(), s.contains("wgpu_off"))
                } else {
                    return Err(format!("unknown WebGPU kernel '{name}'"));
                };
                todo.push((name.clone(), source, offset_table));
            }
        }
        if todo.is_empty() {
            return Ok(());
        }
        let workers = std::env::var("CONCORDE_WGPU_PREWARM_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8))
            .clamp(1, 16)
            .min(todo.len());
        let device = self.device.clone();
        let next = AtomicUsize::new(0);
        let todo_ref = &todo;
        let ready: Vec<Result<PipelineEntry, String>> = std::thread::scope(|scope| {
            let mut threads = Vec::with_capacity(workers);
            for _ in 0..workers {
                let device = device.clone();
                let next = &next;
                threads.push(scope.spawn(move || {
                    let mut out = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= todo_ref.len() {
                            break;
                        }
                        let (name, source, offset_table) = &todo_ref[i];
                        out.push((i, compile_pipeline(&device, name, source, *offset_table)));
                    }
                    out
                }));
            }
            let mut slots: Vec<Option<Result<PipelineEntry, String>>> =
                (0..todo.len()).map(|_| None).collect();
            for thread in threads {
                for (i, result) in thread.join().expect("WebGPU prewarm thread panicked") {
                    slots[i] = Some(result);
                }
            }
            slots.into_iter().map(|s| s.expect("WebGPU prewarm missing result")).collect()
        });
        let mut err = None;
        let mut cached = self.pipelines.borrow_mut();
        for (result, (name, _, _)) in ready.into_iter().zip(todo) {
            match result {
                Ok(entry) => {
                    cached.insert(name, Rc::new(entry));
                }
                Err(e) => {
                    err.get_or_insert(e);
                }
            }
        }
        match err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Allocates a zero-initialized buffer of `len` elements with extra `wgpu::BufferUsages` (e.g. `INDIRECT`).
    pub fn alloc_buffer_with_usage<T: Copy>(
        &self,
        len: usize,
        extra: wgpu::BufferUsages,
    ) -> Result<GpuBuffer<T>, String> {
        let size = padded_size::<T>(len)?;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("concorde-webgpu buffer"),
            size,
            usage: COPY_USAGE | extra,
            mapped_at_creation: false,
        });
        Ok(GpuBuffer::new(buffer, len))
    }

    /// Allocates a zero-initialized buffer of `len` elements.
    pub fn alloc_buffer<T: Copy>(&self, len: usize) -> Result<GpuBuffer<T>, String> {
        self.alloc_buffer_with_usage(len, wgpu::BufferUsages::empty())
    }

    /// Allocates a zero-initialized buffer usable as an indirect dispatch argument buffer.
    pub fn alloc_indirect_buffer<T: Copy>(&self, len: usize) -> Result<GpuBuffer<T>, String> {
        self.alloc_buffer_with_usage(len, wgpu::BufferUsages::INDIRECT)
    }

    /// Alias of [`Self::alloc_buffer`]: WebGPU guarantees new buffers are zero-initialized.
    pub fn alloc_zeroed<T: Copy>(&self, len: usize) -> Result<GpuBuffer<T>, String> {
        self.alloc_buffer(len)
    }

    /// Uploads `data` into a new GPU buffer.
    pub fn upload_slice<T: bytemuck::Pod>(&self, data: &[T]) -> Result<GpuBuffer<T>, String> {
        let buf = self.alloc_buffer::<T>(data.len())?;
        if !data.is_empty() {
            self.write_buffer(&buf, data)?;
        }
        Ok(buf)
    }

    /// Writes the first `data.len()` elements of `buf` from the host.
    pub fn write_buffer<T: Copy + bytemuck::Pod>(&self, buf: &GpuBuffer<T>, data: &[T]) -> Result<(), String> {
        if data.len() > buf.len {
            return Err(format!("write_buffer: {} elements exceed buffer length {}", data.len(), buf.len));
        }
        if data.is_empty() {
            return Ok(());
        }
        self.queue.write_buffer(&buf.buffer, 0, bytemuck::cast_slice(data));
        Ok(())
    }

    /// A lazy, thread-safe readback handle for `buf` (used by the host mirror cache when the CPU reads a GPU-written
    /// host allocation).
    pub fn readback_handle(&self, buf: &GpuBuffer<u8>) -> ReadbackHandle {
        ReadbackHandle {
            device: self.device.clone(),
            queue: self.queue.clone(),
            buffer: buf.buffer.clone(),
            len: buf.len,
        }
    }

    /// Copies `buf` back to the host and blocks until the readback has completed.
    pub fn read_buffer<T: Copy + bytemuck::Pod>(&self, buf: &GpuBuffer<T>) -> Result<Vec<T>, String> {
        let elem = std::mem::size_of::<T>();
        let byte_len = buf.len * elem;
        if byte_len == 0 {
            return Ok(Vec::new());
        }
        let padded = align_up(byte_len as u64, 4);
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("concorde-webgpu readback"),
            size: padded,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder =
            self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("readback") });
        encoder.copy_buffer_to_buffer(&buf.buffer, 0, &staging, 0, byte_len as u64);
        self.queue.submit(Some(encoder.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("device poll failed: {e:?}"))?;
        rx.recv()
            .map_err(|_| "buffer map callback dropped".to_string())?
            .map_err(|e| format!("buffer map failed: {e:?}"))?;
        let mapped = slice.get_mapped_range().map_err(|e| format!("mapped range failed: {e:?}"))?;
        let mut bytes = vec![0u8; byte_len];
        bytes.copy_from_slice(&mapped[..byte_len]);
        drop(mapped);
        staging.unmap();
        Ok(bytes.chunks_exact(elem).map(bytemuck::pod_read_unaligned).collect())
    }

    /// Allocates a temporary buffer owned by the caller. No pooling yet; matches the Metal primitive API shape.
    pub(crate) fn scratch<T: Copy>(&self, _batch: &CommandBatch, len: usize) -> Result<GpuBuffer<T>, String> {
        self.alloc_buffer(len)
    }

    /// Starts recording a command batch (one compute pass, dispatches in encode order).
    pub fn begin_batch(&self) -> Result<CommandBatch, String> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("concorde-webgpu batch") });
        let pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default()).forget_lifetime();
        Ok(CommandBatch {
            device: self.device.clone(),
            queue: self.queue.clone(),
            limits: self.limits.clone(),
            encoder: RefCell::new(Some(encoder)),
            pass: RefCell::new(Some(pass)),
            pipeline: RefCell::new(None),
            bindings: RefCell::new(Vec::new()),
            offsets: RefCell::new([0; 32]),
            arena: RefCell::new(ParamArena::default()),
            dispatches: Cell::new(0),
            committed: Cell::new(false),
        })
    }
}

#[derive(Default)]
struct ParamArena {
    chunks: Vec<wgpu::Buffer>,
    used: u64,
}

impl ParamArena {
    fn stage(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        limits: &wgpu::Limits,
        bytes: &[u8],
    ) -> (wgpu::Buffer, u64) {
        let align = u64::from(limits.min_storage_buffer_offset_alignment.max(4));
        let data_len = align_up((bytes.len() as u64).max(4), 4);
        let slot_len = align_up(data_len, align);
        let need_new = self.chunks.is_empty() || self.used + slot_len > ARENA_CHUNK_BYTES;
        if need_new {
            let chunk_size = align_up(slot_len.max(ARENA_CHUNK_BYTES), 256);
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("concorde-webgpu params"),
                size: chunk_size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.chunks.push(buffer);
            self.used = 0;
        }
        let chunk = self.chunks.last().expect("arena has a chunk").clone();
        let offset = self.used;
        let mut padded = vec![0u8; data_len as usize];
        padded[..bytes.len()].copy_from_slice(bytes);
        queue.write_buffer(&chunk, offset, &padded);
        self.used += slot_len;
        (chunk, offset)
    }
}

#[derive(Clone)]
struct Slot {
    buffer: wgpu::Buffer,
    offset: u64,
}

/// An open command batch: one WebGPU compute pass with dispatches in encode order.
pub struct CommandBatch {
    device: wgpu::Device,
    queue: wgpu::Queue,
    limits: wgpu::Limits,
    encoder: RefCell<Option<wgpu::CommandEncoder>>,
    pass: RefCell<Option<wgpu::ComputePass<'static>>>,
    pipeline: RefCell<Option<Rc<PipelineEntry>>>,
    bindings: RefCell<Vec<Option<Slot>>>,
    offsets: RefCell<[u32; 32]>,
    arena: RefCell<ParamArena>,
    dispatches: Cell<u32>,
    committed: Cell<bool>,
}

impl Drop for CommandBatch {
    fn drop(&mut self) {
        // Drop the pass before the encoder it was recorded into.
        let pass = self.pass.borrow_mut().take();
        drop(pass);
        let encoder = self.encoder.borrow_mut().take();
        drop(encoder);
    }
}

impl CommandBatch {
    /// Makes `pipeline` the active pipeline for following dispatches.
    pub fn bind_pipeline(&self, pipeline: Rc<PipelineEntry>) {
        *self.pipeline.borrow_mut() = Some(pipeline);
        self.bindings.borrow_mut().clear();
        *self.offsets.borrow_mut() = [0; 32];
    }

    fn bind_slot(&self, index: usize, slot: Slot) {
        let mut bindings = self.bindings.borrow_mut();
        if bindings.len() <= index {
            bindings.resize(index + 1, None);
        }
        bindings[index] = Some(slot);
    }

    /// Binds a whole buffer at slot `index`.
    pub fn set_buffer<T: Copy>(&self, index: usize, buf: &GpuBuffer<T>) {
        self.set_buffer_offset(index, buf, 0);
    }

    /// Binds `buf` starting at `byte_offset` bytes. Stage kernels registered through `register_wgsl` with
    /// `wgpu_off` in their source take the offset through the binding-31 byte-offset table instead, so any
    /// 4-byte-aligned offset works; other kernels require a multiple of `min_storage_buffer_offset_alignment`.
    pub fn set_buffer_offset<T: Copy>(&self, index: usize, buf: &GpuBuffer<T>, byte_offset: usize) {
        let table = self.pipeline.borrow().as_ref().is_some_and(|p| p.offset_table);
        if table {
            assert!(
                byte_offset % 4 == 0,
                "WebGPU offset-table binding {index} offset {byte_offset} must be 4-byte aligned"
            );
            assert!(index < 32, "WebGPU offset-table binding index {index} out of range");
            let mut offs = self.offsets.borrow_mut();
            offs[index] = u32::try_from(byte_offset).expect("storage buffer offset exceeds u32");
            drop(offs);
            self.bind_slot(index, Slot { buffer: buf.buffer.clone(), offset: 0 });
            return;
        }
        let align = u64::from(self.limits.min_storage_buffer_offset_alignment.max(4));
        assert!(
            (byte_offset as u64).is_multiple_of(align),
            "WebGPU storage buffer binding offset {byte_offset} must be a multiple of {align}"
        );
        self.bind_slot(index, Slot { buffer: buf.buffer.clone(), offset: byte_offset as u64 });
    }

    /// Sets the binding-31 offset-table entry for `index` without binding a buffer. Stage kernels use this for a
    /// logical binding that aliases another binding's storage variable at a different byte offset.
    pub fn set_offset_only(&self, index: usize, byte_offset: usize) {
        let table = self.pipeline.borrow().as_ref().is_some_and(|p| p.offset_table);
        assert!(table, "WebGPU offset-only binding {index} requires a wgpu_off kernel");
        assert!(index < 32, "WebGPU offset-table binding index {index} out of range");
        assert!(
            byte_offset % 4 == 0,
            "WebGPU offset-table binding {index} offset {byte_offset} must be 4-byte aligned"
        );
        self.offsets.borrow_mut()[index] = u32::try_from(byte_offset).expect("storage buffer offset exceeds u32");
    }

    /// Stages a copy of `val` (up to a few KiB) as a read-only storage binding and binds it at slot `index`.
    pub fn set_bytes<T: Copy + bytemuck::Pod>(&self, index: usize, val: &T) {
        self.set_bytes_raw(index, bytemuck::bytes_of(val));
    }

    /// Stages a raw byte string as a read-only storage binding at slot `index` (padded to a 4-byte multiple).
    pub fn set_bytes_raw(&self, index: usize, bytes: &[u8]) {
        let mut arena = self.arena.borrow_mut();
        let (buffer, offset) = arena.stage(&self.device, &self.queue, &self.limits, bytes);
        drop(arena);
        if index < 32 {
            self.offsets.borrow_mut()[index] = 0;
        }
        self.bind_slot(index, Slot { buffer, offset });
    }

    /// Number of dispatches encoded so far.
    pub fn dispatch_count(&self) -> u32 {
        self.dispatches.get()
    }

    fn build_bind_group(&self, entry: &PipelineEntry) -> wgpu::BindGroup {
        let off_stage = if entry.offset_table {
            let offs = *self.offsets.borrow();
            let bytes = bytemuck::cast_slice::<u32, u8>(&offs);
            let mut arena = self.arena.borrow_mut();
            Some(arena.stage(&self.device, &self.queue, &self.limits, bytes))
        } else {
            None
        };
        let bindings = self.bindings.borrow();
        let mut entries: Vec<wgpu::BindGroupEntry<'_>> = bindings
            .iter()
            .enumerate()
            .filter_map(|(binding, slot)| {
                slot.as_ref().map(|slot| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &slot.buffer,
                        offset: slot.offset,
                        size: None,
                    }),
                })
            })
            .collect();
        if let Some((buf, offset)) = &off_stage {
            entries.push(wgpu::BindGroupEntry {
                binding: 31,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: buf,
                    offset: *offset,
                    size: Some(wgpu::BufferSize::new(128).unwrap()),
                }),
            });
        }
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("concorde-webgpu dispatch"),
            layout: &entry.layout,
            entries: &entries,
        });
        drop(entries);
        drop(bindings);
        self.bindings.borrow_mut().clear();
        group
    }

    /// Dispatch `num_groups` workgroups. `tg_size` is checked against the pipeline's workgroup size by wgpu and kept
    /// in the signature to mirror the Metal runtime.
    pub fn dispatch_threadgroups(&self, num_groups: usize, tg_size: usize) -> Result<(), String> {
        if num_groups == 0 {
            self.bindings.borrow_mut().clear();
            return Ok(());
        }
        let entry = self.pipeline.borrow().clone().ok_or("no pipeline bound")?;
        let max = self.limits.max_compute_workgroups_per_dimension as usize;
        if num_groups > max {
            return Err(format!(
                "dispatch of kernel '{}' needs {num_groups} workgroups of {tg_size} threads, WebGPU limit is {max} per dimension",
                entry.name
            ));
        }
        let group = self.build_bind_group(&entry);
        let mut pass = self.pass.borrow_mut();
        let pass = pass.as_mut().ok_or("batch already committed")?;
        pass.set_pipeline(&entry.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(num_groups as u32, 1, 1);
        self.dispatches.set(self.dispatches.get() + 1);
        Ok(())
    }

    /// Dispatch with the workgroup count read on the GPU from `args[at..at + 3]` (`[x, y, z]`, 4-byte aligned).
    pub fn dispatch_threadgroups_indirect(
        &self,
        args: &GpuBuffer<u32>,
        at: usize,
        _tg_size: usize,
    ) -> Result<(), String> {
        assert!(args.len() >= at + 3, "indirect args buffer too small");
        let byte_offset = (at * 4) as u64;
        if !byte_offset.is_multiple_of(4) {
            return Err(format!("indirect dispatch offset {byte_offset} must be a multiple of 4"));
        }
        let entry = self.pipeline.borrow().clone().ok_or("no pipeline bound")?;
        let group = self.build_bind_group(&entry);
        let mut pass = self.pass.borrow_mut();
        let pass = pass.as_mut().ok_or("batch already committed")?;
        pass.set_pipeline(&entry.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups_indirect(&args.buffer, byte_offset);
        self.dispatches.set(self.dispatches.get() + 1);
        Ok(())
    }

    /// Dispatch exact total threads (`ceil(total / tg_size)` groups); the kernel's own bounds check keeps it safe
    /// when `total` is not a multiple of `tg_size`.
    pub fn dispatch_threads(&self, total_threads: usize, tg_size: usize) -> Result<(), String> {
        if total_threads == 0 {
            return Ok(());
        }
        let tg = tg_size.min(total_threads).max(1);
        let groups = total_threads.div_ceil(tg);
        self.dispatch_threadgroups(groups, tg)
    }

    /// Dispatch `total_threads` for a kernel that strides over the grid (`num_workgroups.x * workgroup_size`),
    /// clamping the grid to `max_compute_workgroups_per_dimension` so large tables fit WebGPU's 1D limit.
    pub fn dispatch_threads_strided(&self, total_threads: usize, tg_size: usize) -> Result<(), String> {
        if total_threads == 0 {
            return Ok(());
        }
        let tg = tg_size.min(total_threads).max(1);
        let max = self.limits.max_compute_workgroups_per_dimension as usize;
        let groups = total_threads.div_ceil(tg).min(max);
        self.dispatch_threadgroups(groups, tg)
    }

    /// Ends recording, submits to the queue, and returns a handle to wait on.
    pub fn commit(self) -> PendingBatch {
        self.committed.set(true);
        let pass = self.pass.borrow_mut().take();
        drop(pass);
        let encoder = self.encoder.borrow_mut().take().expect("batch encoder");
        let command = encoder.finish();
        let submission = self.queue.submit(Some(command));
        let chunks = std::mem::take(&mut self.arena.borrow_mut().chunks);
        PendingBatch { device: self.device.clone(), submission, dispatches: self.dispatches.get(), _keepalive: chunks }
    }

    /// Commit and block until the GPU completes.
    pub fn commit_and_wait(self) -> Result<f64, String> {
        self.commit().wait()
    }
}

/// A submitted batch. `wait` blocks until it completes.
#[must_use = "a committed batch must be waited on before its results are read"]
pub struct PendingBatch {
    device: wgpu::Device,
    submission: wgpu::SubmissionIndex,
    dispatches: u32,
    _keepalive: Vec<wgpu::Buffer>,
}

impl PendingBatch {
    pub fn dispatch_count(&self) -> u32 {
        self.dispatches
    }

    /// Blocks until the GPU finished this submission. WebGPU timestamps are not enabled, so the returned time is
    /// `0.0` (the Metal runtime returns hardware GPU time here).
    pub fn wait(self) -> Result<f64, String> {
        self.device
            .poll(wgpu::PollType::Wait { submission_index: Some(self.submission), timeout: None })
            .map_err(|e| format!("device poll failed: {e:?}"))?;
        Ok(0.0)
    }
}
