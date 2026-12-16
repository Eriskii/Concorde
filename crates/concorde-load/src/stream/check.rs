//! The pieces of discovery that are not about one file's phases: resolving the files a declaration names, and the
//! shape of what the walk on tokens found, compared with the arena's walk after parsing.

use super::types::Child;
use crate::found::{Found, Parent};
use crate::pending::PendKind;
use std::path::PathBuf;
use std::sync::atomic::AtomicU8;

/// What the walk on tokens found, compared with the arena's walk after parsing: the fields that can differ, and a
/// hash of each module's path and candidate files.
#[derive(PartialEq, Eq)]
pub struct Shape {
    mods: Vec<(u32, u8, u32, Parent, u64)>,
    branches: Vec<(u32, u32)>,
    includes: Vec<u32>,
}

fn mix(h: u64, x: u64) -> u64 {
    (h ^ x).wrapping_mul(0x0100_0000_01b3).rotate_left(23)
}

fn hash_str(mut h: u64, s: &[u8]) -> u64 {
    for c in s.chunks(8) {
        let mut w = [0u8; 8];
        w[..c.len()].copy_from_slice(c);
        h = mix(h, u64::from_le_bytes(w));
    }
    mix(h, s.len() as u64)
}

impl Shape {
    pub fn of(f: &Found, includes: Vec<u32>) -> Shape {
        let hash = |m: &crate::found::RawMod| {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for p in &m.path {
                h = hash_str(h, p.as_bytes());
            }
            for (path, rel) in &m.cands {
                h = hash_str(h, path.as_os_str().as_encoded_bytes());
                h = hash_str(h, rel.as_deref().unwrap_or("").as_bytes());
            }
            h
        };
        Shape {
            mods: f.mods.iter().map(|m| (m.decl_tok, m.flags, m.name_local, m.parent, hash(m))).collect(),
            branches: f.branches.iter().map(|b| (b.lo, b.hi)).collect(),
            includes,
        }
    }

    /// The first difference with `other`, for the message of a mismatch.
    pub fn describe_diff(&self, other: &Shape) -> String {
        if self.mods.len() != other.mods.len() {
            return format!("{} modules on tokens, {} in the arena", self.mods.len(), other.mods.len());
        }
        if let Some(i) = (0..self.mods.len()).find(|&i| self.mods[i] != other.mods[i]) {
            return format!("module {i}: tokens {:?}, arena {:?}", self.mods[i], other.mods[i]);
        }
        if self.branches != other.branches {
            return format!("branches: tokens {:?}, arena {:?}", self.branches, other.branches);
        }
        format!("includes: tokens {:?}, arena {:?}", self.includes, other.includes)
    }

    pub fn same(&self, other: &Shape) -> bool {
        self == other
    }
}

pub fn atomic_u8<'a>(p: *mut u8, len: usize) -> &'a [AtomicU8] {
    // SAFETY: `AtomicU8` has the layout of `u8`; the caller keeps the memory alive and uses it atomically only.
    unsafe { std::slice::from_raw_parts(p.cast::<AtomicU8>(), len) }
}

/// The first existing candidate as a child to load, or a child with the message that none exists.
pub fn stat_child(
    cands: &[(PathBuf, Option<String>)],
    crate_id: u16,
    kind: PendKind,
    module: u32,
    includer: u32,
    mpath: &[String],
) -> Child {
    for (path, rel) in cands {
        if let Ok(m) = std::fs::metadata(path)
            && m.is_file()
        {
            let st = match kind {
                PendKind::Module => Some(std::sync::Arc::new(crate::output::FileState {
                    dir: crate::modpath::DirCtx::of_file(path, rel.clone()),
                    path: mpath.to_vec(),
                })),
                PendKind::Root => Some(std::sync::Arc::new(crate::output::FileState {
                    dir: crate::modpath::DirCtx::crate_root(path),
                    path: Vec::new(),
                })),
                _ => None,
            };
            return Child {
                crate_id,
                kind,
                module,
                includer,
                path: path.clone(),
                st,
                size: u32::try_from(m.len()).unwrap_or(u32::MAX),
                missing: None,
            };
        }
    }
    let list: Vec<_> = cands.iter().map(|c| c.0.display().to_string()).collect();
    Child {
        crate_id,
        kind,
        module,
        includer,
        path: cands[0].0.clone(),
        st: None,
        size: 0,
        missing: Some(format!("{} not found", list.join(" or "))),
    }
}
