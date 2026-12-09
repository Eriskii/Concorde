//! Parallel loading of many files into one GPU-visible byte buffer.
//!
//! This matches the shared source model of the compiler (one `src: [u8]` plus `file_start: [u32]`). Measured on
//! warm page cache, reading with four threads straight into a fresh Metal buffer is about 2x faster than reading
//! with one thread and about 2.5x faster than `map_file` followed by the first GPU use (the GPU wiring of a mapped
//! file costs as much as the copy, see `examples/bench_mmap.rs`), because the page faults of the fresh destination
//! buffer, which dominate, run in parallel.

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

use objc2_metal::MTLBuffer;

use crate::buffer::GpuBuffer;
use crate::context::MetalContext;

/// Zero bytes guaranteed after the last byte of `LoadedFiles::bytes`, so kernels may read a few bytes ahead.
pub const LOAD_PAD: usize = 64;

/// Files laid out back to back in one buffer.
pub struct LoadedFiles {
    /// All file contents concatenated, followed by `LOAD_PAD` zero bytes (not counted in `bytes.len()`).
    pub bytes: GpuBuffer<u8>,
    /// `paths.len() + 1` entries: file `i` is `bytes[file_start[i]..file_start[i + 1]]`.
    pub file_start: Vec<u32>,
}

/// Files are split into pieces of at most this many bytes so that one huge file also loads in parallel.
const PIECE: usize = 4 << 20;

impl MetalContext {
    /// Reads every file of `paths` into one `StorageModeShared` buffer using `threads` threads (0 means 4; more
    /// than 4 stopped helping on the test machine). Fails, naming the file, if any file cannot be read, changed size
    /// while loading, or the total exceeds 4 GiB (`file_start` is `u32`). An empty `paths` gives an empty buffer.
    pub fn load_files<P: AsRef<Path> + Sync>(&self, paths: &[P], threads: usize) -> Result<LoadedFiles, String> {
        let threads = if threads == 0 { 4 } else { threads };
        let sizes = parallel_sizes(paths, threads)?;
        let mut file_start = Vec::with_capacity(paths.len() + 1);
        let mut total = 0usize;
        for &s in &sizes {
            file_start.push(u32::try_from(total).map_err(|_| "loaded files exceed 4 GiB".to_string())?);
            total += s;
        }
        file_start.push(u32::try_from(total).map_err(|_| "loaded files exceed 4 GiB".to_string())?);

        let raw = self.alloc_raw(total + LOAD_PAD)?;
        // Fresh pages read as zero, but do not rely on it: zero the padding explicitly. `all` aliases `raw`'s memory,
        // which stays alive (and is not otherwise touched) until the threads below have joined.
        let all = unsafe { std::slice::from_raw_parts_mut(raw.contents().as_ptr().cast::<u8>(), total + LOAD_PAD) };
        all[total..].fill(0);

        // Work items: (file index, offset in file, destination slice), pieces in file order.
        let mut items: Vec<(usize, usize, &mut [u8])> = Vec::new();
        let mut rest: &mut [u8] = &mut all[..total];
        for (i, &size) in sizes.iter().enumerate() {
            let (mut file_part, tail) = rest.split_at_mut(size);
            rest = tail;
            let mut offset = 0;
            while !file_part.is_empty() {
                let (piece, next) = file_part.split_at_mut(file_part.len().min(PIECE));
                file_part = next;
                items.push((i, offset, piece));
                offset += PIECE;
            }
        }
        // Deal contiguous runs of items to threads so each gets about the same number of bytes.
        let per_thread = total.div_ceil(threads).max(1);
        let mut buckets: Vec<Vec<(usize, usize, &mut [u8])>> = (0..threads).map(|_| Vec::new()).collect();
        let mut acc = 0usize;
        for item in items {
            let b = (acc / per_thread).min(threads - 1);
            acc += item.2.len();
            buckets[b].push(item);
        }
        let results: Vec<Result<(), String>> = std::thread::scope(|scope| {
            let handles: Vec<_> = buckets
                .into_iter()
                .filter(|b| !b.is_empty())
                .map(|bucket| {
                    scope.spawn(move || {
                        let mut open: Option<(usize, File)> = None;
                        for (i, offset, dst) in bucket {
                            let path = paths[i].as_ref();
                            if open.as_ref().is_none_or(|(j, _)| *j != i) {
                                let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
                                open = Some((i, f));
                            }
                            let file = &open.as_ref().unwrap().1;
                            file.read_exact_at(dst, offset as u64)
                                .map_err(|e| format!("read {} (changed while loading?): {e}", path.display()))?;
                        }
                        Ok(())
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("loader thread panicked")).collect()
        });
        results.into_iter().collect::<Result<Vec<()>, String>>()?;
        Ok(LoadedFiles { bytes: GpuBuffer::from_raw(raw, total), file_start })
    }
}

fn parallel_sizes<P: AsRef<Path> + Sync>(paths: &[P], threads: usize) -> Result<Vec<usize>, String> {
    let chunk = paths.len().div_ceil(threads).max(1);
    let parts: Vec<Result<Vec<usize>, String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = paths
            .chunks(chunk)
            .map(|part| {
                scope.spawn(move || {
                    part.iter()
                        .map(|p| {
                            let p = p.as_ref();
                            std::fs::metadata(p)
                                .map(|m| m.len() as usize)
                                .map_err(|e| format!("stat {}: {e}", p.display()))
                        })
                        .collect::<Result<Vec<usize>, String>>()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("stat thread panicked")).collect()
    });
    let mut sizes = Vec::with_capacity(paths.len());
    for part in parts {
        sizes.extend(part?);
    }
    Ok(sizes)
}
