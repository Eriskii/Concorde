//! Zero-copy file I/O: mmapped files wrapped as Metal buffers with `newBufferWithBytesNoCopy`.
//!
//! - `MetalContext::map_file` / `map_file_region`: a read-only input. The GPU reads the page-cache pages directly.
//! - `MetalContext::create_output_file`: a writable `MAP_SHARED` file the GPU writes directly; `OutputFile::finish`
//!   trims it to its real size.
//!
//! The returned `GpuBuffer` owns the mapping: it is `munmap`ed by the Metal buffer's deallocator when the last
//! reference (including one held by an in-flight command buffer) goes away.
//!
//! Metal needs a page-aligned address and a whole number of pages, so the mapping is rounded up to the page size
//! (16 KiB on Apple Silicon). The bytes between the end of the data and the end of the last page read as zero for
//! inputs. A `GpuBuffer`'s `len` is the data length, not the rounded length.
//!
//! Measured (`examples/bench_mmap.rs`, warm page cache, M5 Pro): mapping itself is free (0.05 ms for 64 MiB), but
//! the first GPU use of a mapped file costs about as much as reading it (8 ms for 64 MiB, the driver wires every
//! 16 KiB page), so for inputs the zero-copy route is no faster than `read` into a Metal buffer and slower than
//! `MetalContext::load_files` (4 threads, 3.2 ms for 64 MiB). For outputs it wins big: 2.3 ms against 12 ms for
//! "fill a Metal buffer, then `fs::write`" at 64 MiB.
//!
//! One buffer per file: kernels see a single `device uchar*`. Binding thousands of separate files is not possible
//! without argument buffers; use `load_files` to get one buffer for many files.

use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;

use block2::RcBlock;
use objc2_metal::{MTLDevice, MTLResourceOptions};

use crate::context::{GpuBuffer, MetalContext};

fn page_size() -> usize {
    unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
}

fn round_up(n: usize, to: usize) -> usize {
    n.div_ceil(to) * to
}

impl MetalContext {
    /// Maps the whole file read-only and wraps it. Returns a buffer of `file_len` bytes (empty files give an empty
    /// buffer). Kernels must only read it. Fails if the file cannot be opened, mapped, or wrapped.
    pub fn map_file(&self, path: &Path) -> Result<GpuBuffer<u8>, String> {
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let len = file.metadata().map_err(|e| format!("stat {}: {e}", path.display()))?.len() as usize;
        self.map_file_region_of(&file, 0, len, path)
    }

    /// Maps `len` bytes of the file starting at `offset` (a multiple of the page size) read-only and wraps them.
    /// The region must lie inside the file.
    pub fn map_file_region(&self, path: &Path, offset: u64, len: usize) -> Result<GpuBuffer<u8>, String> {
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let file_len = file.metadata().map_err(|e| format!("stat {}: {e}", path.display()))?.len();
        if !offset.is_multiple_of(page_size() as u64) {
            return Err(format!("map_file_region: offset {offset} is not page aligned"));
        }
        if offset + len as u64 > file_len {
            return Err(format!("map_file_region: region {offset}+{len} exceeds file length {file_len}"));
        }
        self.map_file_region_of(&file, offset, len, path)
    }

    fn map_file_region_of(&self, file: &File, offset: u64, len: usize, path: &Path) -> Result<GpuBuffer<u8>, String> {
        if len == 0 {
            return self.alloc_zeroed::<u8>(0);
        }
        let map_len = round_up(len, page_size());
        let ptr = unsafe {
            libc::mmap(std::ptr::null_mut(), map_len, libc::PROT_READ, libc::MAP_PRIVATE, file.as_raw_fd(), offset as _)
        };
        if ptr == libc::MAP_FAILED {
            return Err(format!("mmap {}: {}", path.display(), std::io::Error::last_os_error()));
        }
        self.wrap_mapping(ptr, map_len, len)
    }

    /// Wraps an existing page-aligned mapping; unmaps it (also on failure).
    fn wrap_mapping(&self, ptr: *mut c_void, map_len: usize, len: usize) -> Result<GpuBuffer<u8>, String> {
        let dealloc = RcBlock::new(move |p: NonNull<c_void>, l: usize| unsafe {
            libc::munmap(p.as_ptr(), l);
        });
        let raw = unsafe {
            self.device().newBufferWithBytesNoCopy_length_options_deallocator(
                NonNull::new(ptr).ok_or("null mapping")?,
                map_len,
                MTLResourceOptions::StorageModeShared,
                Some(&dealloc),
            )
        };
        match raw {
            Some(raw) => Ok(GpuBuffer::from_raw(raw, len)),
            None => {
                unsafe { libc::munmap(ptr, map_len) };
                Err(format!("Metal refused to wrap a {map_len} byte mapping without copying"))
            }
        }
    }

    /// Creates (or truncates) `path`, sizes it to at least `capacity` bytes, and maps it read-write and shared, so
    /// kernels can write the file's bytes directly. Contents start as zero. Call `OutputFile::finish` after the
    /// batch completed.
    pub fn create_output_file(&self, path: &Path, capacity: usize) -> Result<OutputFile, String> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .map_err(|e| format!("create {}: {e}", path.display()))?;
        let map_len = round_up(capacity.max(1), page_size());
        file.set_len(map_len as u64).map_err(|e| format!("resize {}: {e}", path.display()))?;
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                map_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(format!("mmap {}: {}", path.display(), std::io::Error::last_os_error()));
        }
        let buffer = self.wrap_mapping(ptr, map_len, capacity)?;
        Ok(OutputFile { buffer, file, path: path.to_path_buf() })
    }
}

/// A file the GPU writes directly. See `MetalContext::create_output_file`.
pub struct OutputFile {
    buffer: GpuBuffer<u8>,
    file: File,
    path: PathBuf,
}

impl OutputFile {
    /// The file's bytes, `capacity` long. Kernels write it; after the batch completed the CPU may read it too.
    pub fn buffer(&self) -> &GpuBuffer<u8> {
        &self.buffer
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Unmaps the file, truncates it to `len` bytes (`len <= capacity`) and sets its Unix permission bits to
    /// `mode` (e.g. `0o755`). Must be called after the batch that writes the buffer completed. Data the GPU wrote
    /// is in the page cache, so a later `read` or `exec` of the path sees it.
    pub fn finish(self, len: usize, mode: u32) -> Result<(), String> {
        use std::os::unix::fs::PermissionsExt;
        if len > self.buffer.len() {
            return Err(format!("finish: length {len} exceeds capacity {}", self.buffer.len()));
        }
        let Self { buffer, file, path } = self;
        drop(buffer);
        file.set_len(len as u64).map_err(|e| format!("truncate {}: {e}", path.display()))?;
        file.set_permissions(std::fs::Permissions::from_mode(mode))
            .map_err(|e| format!("chmod {}: {e}", path.display()))
    }
}
