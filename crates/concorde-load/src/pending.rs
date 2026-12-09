//! Files waiting to be read, how they are found on disk, and the read-and-lex step of a level.

use crate::driver::Loader;
use crate::merge::par;
use crate::output::*;
use concorde_lex::LexLimits;
use concorde_lex::cpu::{CpuLexOutput, Pool};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PendKind {
    Root,
    Module,
    Include,
    /// `include_str!` / `include_bytes!`: read, not lexed.
    Data,
}

/// A file some earlier level asked for, with the places it may be.
pub(crate) struct Pending {
    pub crate_id: u16,
    pub module: u32,
    pub kind: PendKind,
    pub cands: Vec<(PathBuf, Option<String>)>,
    /// The including file for `Include` and `Data`.
    pub includer: u32,
    pub path: Vec<String>,
}

pub(crate) struct Resolved {
    pub cand: usize,
    pub size: usize,
    pub bytes: Option<Vec<u8>>,
}

pub(crate) fn span(id: usize, threads: usize, len: usize) -> (usize, usize) {
    (len * id / threads, len * (id + 1) / threads)
}

/// Finds, for every pending file, the first candidate that exists (probing in parallel), reading `Data` files.
pub(crate) fn resolve(pool: &Pool, pending: &[Pending]) -> Vec<Option<Resolved>> {
    let slots: Vec<Mutex<Option<Resolved>>> = (0..pending.len()).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    par(pool, if pending.len() < 48 { 1 } else { pool.threads() }, &|_| loop {
        let i = next.fetch_add(1, Relaxed);
        if i >= pending.len() {
            return;
        }
        let p = &pending[i];
        for (c, (path, _)) in p.cands.iter().enumerate() {
            if p.kind == PendKind::Data {
                if let Ok(b) = std::fs::read(path) {
                    *slots[i].lock().unwrap() = Some(Resolved { cand: c, size: b.len(), bytes: Some(b) });
                    break;
                }
            } else if let Ok(m) = std::fs::metadata(path)
                && m.is_file()
            {
                *slots[i].lock().unwrap() = Some(Resolved { cand: c, size: m.len() as usize, bytes: None });
                break;
            }
        }
    });
    slots.into_iter().map(|m| m.into_inner().unwrap()).collect()
}

pub(crate) fn lex_level(lo: &Loader, ld: &Loaded, fs: &[u32], paths: &[&Path]) -> Result<CpuLexOutput, String> {
    let error: Mutex<Option<String>> = Mutex::new(None);
    let base = ld.src.as_mut_ptr() as usize;
    let read = |f: usize| {
        let (a, b) = (fs[f] as usize, fs[f + 1] as usize);
        // SAFETY: file ranges are disjoint and inside the region; only this call writes this range, before lexing.
        let dst = unsafe { std::slice::from_raw_parts_mut((base + a) as *mut u8, b - a) };
        let r = File::open(paths[f])
            .map_err(|e| format!("open {}: {e}", paths[f].display()))
            .and_then(|file| file.read_exact_at(dst, 0).map_err(|e| format!("read {}: {e}", paths[f].display())));
        if let Err(e) = r {
            error.lock().unwrap().get_or_insert(e);
        }
    };
    let bytes = (fs[fs.len() - 1] - fs[0]) as usize;
    let mut limits = LexLimits::for_source(bytes);
    loop {
        let out = lo.lexer().lex_region(&ld.src, fs, limits, Some(&read))?;
        if let Some(e) = error.lock().unwrap().take() {
            return Err(e);
        }
        match out.check() {
            Ok(()) => return Ok(out),
            Err(e) => {
                let grown = limits.grown(out.token_overflow(), out.symbol_overflow());
                if grown == limits {
                    return Err(e);
                }
                limits = grown;
            }
        }
    }
}

pub(crate) fn file_kind(k: PendKind) -> FileKind {
    match k {
        PendKind::Root => FileKind::Root,
        PendKind::Module => FileKind::Module,
        _ => FileKind::Include,
    }
}

pub(crate) fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}
