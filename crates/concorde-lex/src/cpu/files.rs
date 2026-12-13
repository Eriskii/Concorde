//! Reading files and lexing them in one pass: the boot-window job. Sizes are read first (in parallel), then every
//! thread reads a file straight into its place in the page-aligned source region and lexes it while its bytes are
//! still in the core's cache.

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use super::region::SrcRegion;
use super::{CpuLexOutput, CpuLexer};
use crate::lexer::LexLimits;

/// The result of `CpuLexer::lex_paths`.
pub struct LoadedLex {
    /// All files back to back in page-aligned memory (`MetalContext::wrap_pages` makes it a GPU buffer, no copy).
    pub src: SrcRegion,
    /// `paths.len() + 1` entries: file `i` is `src[file_start[i]..file_start[i + 1]]`.
    pub file_start: Vec<u32>,
    pub lex: CpuLexOutput,
    /// Wall time of the size query (before lexing starts).
    pub stat_ms: f64,
}

impl CpuLexer {
    /// Reads `paths` and lexes them with the default limits (and rerunning with larger ones on overflow is the
    /// caller's job: check `lex.check()`). Fails, naming the file, if one cannot be read, is shorter than when its
    /// size was read, or the total exceeds 4 GiB.
    pub fn lex_paths<P: AsRef<Path> + Sync>(&self, paths: &[P]) -> Result<LoadedLex, String> {
        let t0 = std::time::Instant::now();
        let sizes = self.sizes(paths)?;
        let mut file_start = Vec::with_capacity(paths.len() + 1);
        let mut total = 0usize;
        for &s in &sizes {
            file_start.push(u32::try_from(total).map_err(|_| "files exceed 4 GiB".to_string())?);
            total += s;
        }
        file_start.push(u32::try_from(total).map_err(|_| "files exceed 4 GiB".to_string())?);
        let src = SrcRegion::alloc(total)?;
        let stat_ms = t0.elapsed().as_secs_f64() * 1e3;
        let error: Mutex<Option<String>> = Mutex::new(None);
        let base = src.as_mut_ptr() as usize;
        let fs = &file_start;
        let read = |f: usize| {
            let (a, b) = (fs[f] as usize, fs[f + 1] as usize);
            let path = paths[f].as_ref();
            // SAFETY: file ranges are disjoint, inside the region, and only this call writes this range before
            // the file is lexed.
            let dst = unsafe { std::slice::from_raw_parts_mut((base + a) as *mut u8, b - a) };
            let r = File::open(path)
                .map_err(|e| format!("open {}: {e}", path.display()))
                .and_then(|file| file.read_exact_at(dst, 0).map_err(|e| format!("read {}: {e}", path.display())));
            if let Err(e) = r {
                error.lock().unwrap().get_or_insert(e);
            }
        };
        let limits = LexLimits::for_source(total);
        let lex = self.lex_region(&src, &file_start, limits, Some(&read))?;
        if let Some(e) = error.into_inner().unwrap() {
            return Err(e);
        }
        Ok(LoadedLex { src, file_start, lex, stat_ms })
    }

    /// File sizes, queried by all threads.
    fn sizes<P: AsRef<Path> + Sync>(&self, paths: &[P]) -> Result<Vec<usize>, String> {
        let next = AtomicUsize::new(0);
        let out: Vec<std::sync::atomic::AtomicUsize> = (0..paths.len()).map(|_| AtomicUsize::new(0)).collect();
        let error: Mutex<Option<String>> = Mutex::new(None);
        const BATCH: usize = 32;
        self.pool.run(&|_| loop {
            let lo = next.fetch_add(BATCH, Relaxed);
            if lo >= paths.len() {
                return;
            }
            for i in lo..(lo + BATCH).min(paths.len()) {
                let p = paths[i].as_ref();
                match std::fs::metadata(p) {
                    Ok(m) => out[i].store(m.len() as usize, Relaxed),
                    Err(e) => {
                        error.lock().unwrap().get_or_insert(format!("stat {}: {e}", p.display()));
                    }
                }
            }
        });
        if let Some(e) = error.into_inner().unwrap() {
            return Err(e);
        }
        Ok(out.iter().map(|a| a.load(Relaxed)).collect())
    }
}
