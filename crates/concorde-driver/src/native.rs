//! Native libraries besides libSystem: what `-l NAME` and the user crate's `#[link(name = "..")]` name, found as
//! `libNAME.dylib` in the `-L` directories, else in `/usr/lib`. The executable loads each one (`LC_LOAD_DYLIB` by its
//! absolute path) and binds the imports libSystem lacks to the library that exports them (`ModuleBuf::import_lib`).
//! A library on disk is not loaded here: its exports are read from its export trie, so none of its code runs in the
//! compiler. Static archives (`.a`) are not linked: a library found only as one is an error.

use std::collections::HashSet;
use std::ffi::CString;
use std::path::Path;

/// Libraries libSystem holds (every Concorde executable links it).
const SYSTEM_LIBS: &[&str] = &["c", "System", "m", "dl", "pthread", "util", "resolv"];

/// The native libraries of a program, in bind-ordinal order (2, 3, ..), and what each exports.
#[derive(Default)]
pub struct NativeLibs {
    /// Install names (absolute paths).
    pub paths: Vec<String>,
    exports: Vec<Exports>,
}

enum Exports {
    /// The symbols of the library's export trie (with the leading underscore).
    Trie(HashSet<String>),
    /// A library of the shared cache (not on disk): a `dlopen` handle to look symbols up with `dlsym`.
    Loaded(usize),
}

impl NativeLibs {
    /// Finds `names` (system libraries skipped, each once) in `dirs`, then `/usr/lib`.
    pub fn find(names: &[String], dirs: &[String]) -> Result<NativeLibs, String> {
        let mut out = NativeLibs::default();
        for name in names {
            if SYSTEM_LIBS.contains(&name.as_str()) {
                continue;
            }
            let file = format!("lib{name}.dylib");
            let path = match dirs.iter().map(|d| Path::new(d).join(&file)).find(|p| p.is_file()) {
                Some(p) => p.canonicalize().unwrap_or(p).to_string_lossy().into_owned(),
                None => format!("/usr/lib/{file}"),
            };
            if out.paths.contains(&path) {
                continue;
            }
            let exports = if Path::new(&path).is_file() {
                let bytes = std::fs::read(&path).map_err(|e| format!("reading {path}: {e}"))?;
                Exports::Trie(export_names(&bytes).map_err(|e| format!("{path}: {e}"))?)
            } else {
                let c = CString::new(path.clone()).map_err(|e| e.to_string())?;
                // SAFETY: loads a library of the shared cache (a system library) to look symbols up.
                let h = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) } as usize;
                if h == 0 {
                    let a = dirs.iter().any(|d| Path::new(d).join(format!("lib{name}.a")).is_file());
                    return Err(if a {
                        format!("native library `{name}` is a static archive (lib{name}.a): only dylibs are linked")
                    } else {
                        format!(
                            "could not find native library `{name}` (lib{name}.dylib in the -L directories or /usr/lib)"
                        )
                    });
                }
                Exports::Loaded(h)
            };
            out.paths.push(path);
            out.exports.push(exports);
        }
        Ok(out)
    }

    pub fn is_empty(&self) -> bool {
        self.paths.is_empty()
    }

    /// The bind ordinal of the first library that exports `sym` (with its leading underscore): 2 for the first.
    pub fn ordinal_of(&self, sym: &str) -> Option<u8> {
        let i = self.exports.iter().position(|e| match e {
            Exports::Trie(s) => s.contains(sym),
            Exports::Loaded(h) => {
                let Ok(c) = CString::new(sym.strip_prefix('_').unwrap_or(sym)) else { return false };
                // SAFETY: a symbol lookup in a loaded image.
                !unsafe { libc::dlsym(*h as *mut libc::c_void, c.as_ptr()) }.is_null()
            }
        })?;
        u8::try_from(i + 2).ok()
    }
}

fn uleb(b: &[u8], at: &mut usize) -> Result<u64, String> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let x = *b.get(*at).ok_or("export trie: truncated")?;
        *at += 1;
        v |= ((x & 0x7f) as u64) << shift;
        if x & 0x80 == 0 {
            return Ok(v);
        }
    }
    Err("export trie: overlong number".into())
}

fn u32_at(b: &[u8], at: usize) -> Result<u32, String> {
    Ok(u32::from_le_bytes(b.get(at..at + 4).ok_or("truncated Mach-O")?.try_into().unwrap()))
}

/// The exported symbol names of a 64-bit arm64 Mach-O dylib (thin or inside a universal file), from its export trie
/// (`LC_DYLD_EXPORTS_TRIE` or `LC_DYLD_INFO(_ONLY)`).
fn export_names(file: &[u8]) -> Result<HashSet<String>, String> {
    // A universal file: the arm64 slice (CPU_TYPE_ARM64 = 0x0100000c), big-endian headers.
    let b = if file.get(..4) == Some(&[0xca, 0xfe, 0xba, 0xbe]) {
        let be = |at: usize| -> Result<u32, String> {
            Ok(u32::from_be_bytes(file.get(at..at + 4).ok_or("truncated universal header")?.try_into().unwrap()))
        };
        let n = be(4)? as usize;
        let slice = (0..n.min(16))
            .map(|i| 8 + 20 * i)
            .find(|&a| be(a).is_ok_and(|c| c == 0x0100_000c))
            .ok_or("no arm64 slice")?;
        let (off, size) = (be(slice + 8)? as usize, be(slice + 12)? as usize);
        file.get(off..off + size).ok_or("truncated arm64 slice")?
    } else {
        file
    };
    if u32_at(b, 0)? != 0xFEED_FACF {
        return Err("not a 64-bit Mach-O file".into());
    }
    let (ncmds, mut at) = (u32_at(b, 16)?, 32usize);
    let mut trie = None;
    for _ in 0..ncmds.min(4096) {
        let (cmd, size) = (u32_at(b, at)?, u32_at(b, at + 4)? as usize);
        match cmd {
            // LC_DYLD_EXPORTS_TRIE: linkedit_data_command {dataoff, datasize}.
            0x8000_0033 => trie = Some((u32_at(b, at + 8)? as usize, u32_at(b, at + 12)? as usize)),
            // LC_DYLD_INFO(_ONLY): export_off, export_size at the end.
            0x22 | 0x8000_0022 => trie = Some((u32_at(b, at + 40)? as usize, u32_at(b, at + 44)? as usize)),
            _ => {}
        }
        if size < 8 {
            return Err("malformed load command".into());
        }
        at += size;
    }
    let (off, len) = trie.ok_or("no export trie")?;
    let t = b.get(off..off + len).ok_or("export trie out of the file")?;
    // Depth-first over the trie: (node offset, name so far); every node is visited once (a well-formed trie is a tree;
    // the visit count bounds a malformed one).
    let mut names = HashSet::new();
    let mut stack = vec![(0usize, Vec::<u8>::new())];
    let mut visits = 0usize;
    while let Some((node, prefix)) = stack.pop() {
        visits += 1;
        if visits > len + 1 {
            return Err("export trie: cycle".into());
        }
        let mut p = node;
        let term = uleb(t, &mut p)? as usize;
        if term > 0 {
            names.insert(String::from_utf8_lossy(&prefix).into_owned());
        }
        p += term;
        let kids = *t.get(p).ok_or("export trie: truncated")?;
        p += 1;
        for _ in 0..kids {
            let end = p + t
                .get(p..)
                .ok_or("export trie: truncated")?
                .iter()
                .position(|&c| c == 0)
                .ok_or("export trie: edge")?;
            let mut name = prefix.clone();
            name.extend_from_slice(&t[p..end]);
            p = end + 1;
            let child = uleb(t, &mut p)? as usize;
            if child >= len {
                return Err("export trie: child out of range".into());
            }
            stack.push((child, name));
        }
    }
    Ok(names)
}
