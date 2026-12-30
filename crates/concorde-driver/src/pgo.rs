//! Hardware-PMU AutoFDO `.ccprof` ingestion, Mach-O PC-sample symbol mapping, and `concorde pgo-sample` CLI (`P2-1`).
//!
//! Coordinates directly with [`concorde_opt::pgo_profile::ProfileData`] so profiles produced by
//! `concorde pgo-sample` (from live macOS `/usr/bin/sample`, offline `sample` call-tree text, or
//! PC-sample + Mach-O `LC_SYMTAB` traces) feed zero-copy into `concorde build --pgo-profile <path>`
//! and `concorde-opt` (`prefetch`, `layout`, `inline`).

use concorde_opt::pgo_profile::{
    FLAG_SAMPLE_BASED, FuncProfile, ProfileData, canonical_symbol_name, set_active_profile,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// RAII guard installing a [`ProfileData`] into `concorde_opt::pgo_profile` for the duration of
/// one optimization run and clearing it cleanly on drop (preventing cross-run or test leakage).
pub struct ActiveProfileGuard {
    active: bool,
}

impl ActiveProfileGuard {
    /// Loads `path` (if `Some`), installs it as the active process-wide PGO profile, and returns a
    /// guard that clears it on drop. Returns `Ok(guard)` with `active = false` when `path` is `None`.
    pub fn install_from_path(path: Option<&Path>) -> Result<(Self, Option<Arc<ProfileData>>), String> {
        let Some(p) = path else {
            return Ok((Self { active: false }, None));
        };
        let prof = load_ccprof(p)?;
        let arc = Arc::new(prof);
        set_active_profile(Some(Arc::clone(&arc)));
        Ok((Self { active: true }, Some(arc)))
    }
}

impl Drop for ActiveProfileGuard {
    fn drop(&mut self) {
        if self.active {
            set_active_profile(None);
        }
    }
}

/// Atomically writes a finalized `.ccprof` profile to `path`.
pub fn save_ccprof(profile: &mut ProfileData, path: &Path) -> Result<(), String> {
    profile.finalize();
    profile.write_to_file(path)
}

/// Loads and verifies a `.ccprof` profile from `path`.
pub fn load_ccprof(path: &Path) -> Result<ProfileData, String> {
    ProfileData::read_from_file(path)
}

/// Merges multiple [`ProfileData`] snapshots into one finalized profile.
pub fn merge_profiles<'a>(profiles: impl IntoIterator<Item = &'a ProfileData>) -> ProfileData {
    let mut out = ProfileData::new();
    for p in profiles {
        out.merge(p);
    }
    out.finalize();
    out
}

// ---------------------------------------------------------------------------
// macOS `/usr/bin/sample` Call-Tree Parser
// ---------------------------------------------------------------------------

/// Parsed line from the `Call graph:` section of macOS `/usr/bin/sample`.
#[derive(Debug, PartialEq, Eq)]
struct SampleLine<'a> {
    depth: usize,
    count: u64,
    /// Canonical symbol name, or `None` for unsymbolicated `???` frames resolved via [`MachoSymtab`].
    symbol: Option<&'a str>,
    image: Option<&'a str>,
    /// File/image offset from `load address 0x<base> + 0x<off>`.
    load_offset: Option<u64>,
    /// Runtime PC from `[0x<pc>]`.
    pc_addr: Option<u64>,
}

/// Parses one indented call-tree line from macOS `sample` output, handling both symbolicated lines:
/// `    + 1250 _hot_loop  (in mybin) + 112  [0x100004010]`
/// and unsymbolicated `.dSYM`-free lines emitted for Concorde binaries:
/// `    +  461 ???  (in conc_pgo_long)  load address 0x102ea0000 + 0x27818  [0x102ec7818]`
fn parse_sample_tree_line(line: &str) -> Option<SampleLine<'_>> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'+' | b'!' | b':' | b'|') {
        i += 1;
    }
    let depth = i;
    let rest = &line[i..];
    let num_end = rest.find(|c: char| !c.is_ascii_digit())?;
    if num_end == 0 {
        return None;
    }
    let count: u64 = rest[..num_end].parse().ok()?;
    let after_num = rest[num_end..].trim_start();
    if after_num.is_empty() || after_num.starts_with("Thread_") {
        return None;
    }
    let image = after_num.find("(in ").and_then(|pos| {
        let s = &after_num[pos + 4..];
        let end = s.find(')')?;
        Some(s[..end].trim())
    });
    let load_offset = after_num.find("load address ").and_then(|pos| {
        let tail = &after_num[pos + "load address ".len()..];
        let plus = tail.find('+')?;
        let off_tok = tail[plus + 1..].split_whitespace().next()?;
        parse_hex_addr(off_tok)
    });
    let pc_addr = after_num.rfind("[0x").and_then(|pos| {
        let s = &after_num[pos + 1..];
        let end = s.find(']')?;
        parse_hex_addr(&s[..end])
    });

    let mut sym_end = after_num.len();
    for delim in ["  (in ", " (in ", "  [0x", " [0x", " + "] {
        if let Some(pos) = after_num.find(delim) {
            sym_end = sym_end.min(pos);
        }
    }
    let raw_sym = after_num[..sym_end].trim();
    if raw_sym.is_empty() {
        return None;
    }
    let symbol = if raw_sym.starts_with("???") {
        if load_offset.is_none() && pc_addr.is_none() {
            return None;
        }
        None
    } else {
        let canon = canonical_symbol_name(raw_sym);
        if canon.is_empty() {
            return None;
        }
        Some(canon)
    };
    Some(SampleLine { depth, count, symbol, image, load_offset, pc_addr })
}

/// Returns `true` for macOS `sample` thread header lines (`2000 Thread_99999   DispatchQueue_1: ...`),
/// without false-matching function symbols whose names happen to contain `"Thread_"`.
fn is_sample_thread_header(trimmed: &str) -> bool {
    let rest = trimmed.trim_start_matches(|c: char| c.is_ascii_digit());
    rest.len() < trimmed.len() && rest.trim_start().starts_with("Thread_")
}

/// Scans the `Binary Images:` section of macOS `sample` output for the runtime load base of `binary_filter`.
fn find_binary_image_load_base(text: &str, binary_filter: Option<&str>) -> Option<u64> {
    let want = binary_filter?;
    let mut in_images = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("Binary Images:") {
            in_images = true;
            continue;
        }
        if !in_images || trimmed.is_empty() {
            continue;
        }
        let Some(first_tok) = trimmed.split_whitespace().next() else {
            continue;
        };
        let Some(base) = parse_hex_addr(first_tok) else {
            continue;
        };
        if trimmed.contains(&format!(" +{want} "))
            || trimmed.contains(&format!(" {want} "))
            || trimmed.ends_with(&format!("/{want}"))
            || trimmed.ends_with(&format!(" {want}"))
        {
            return Some(base);
        }
    }
    None
}

/// Parses macOS `/usr/bin/sample` text output into a finalized [`ProfileData`], extracting:
/// - Exclusive self-samples (`node.count - sum(direct_children.count)`) per function,
/// - Inclusive entry counts per function, and
/// - `caller -> callee` call-edge counts across the call tree!
///
/// When `binary_filter` is `Some(img)`, only frames whose `(in <image>)` matches `img` (exact or
/// basename match) are recorded (frames without `(in ...)` are kept).
#[cfg(test)]
pub fn parse_macos_sample_output(text: &str, binary_filter: Option<&str>) -> ProfileData {
    parse_macos_sample_output_with_symtab(text, binary_filter, None)
}

/// Like [`parse_macos_sample_output`], resolving unsymbolicated `??? (in <bin>) load address 0x... + 0xOFF [0xPC]`
/// frames against `symtab` so `.dSYM`-free Concorde binaries produce full symbol-level profiles.
pub fn parse_macos_sample_output_with_symtab(
    text: &str,
    binary_filter: Option<&str>,
    symtab: Option<&MachoSymtab>,
) -> ProfileData {
    struct StackFrame {
        depth: usize,
        symbol: String,
        in_target: bool,
        inclusive: u64,
        child_sum: u64,
    }

    let mut prof = ProfileData::new();
    prof.flags |= FLAG_SAMPLE_BASED;

    let image_base = find_binary_image_load_base(text, binary_filter);
    let mut in_call_graph = !text.contains("Call graph:");
    let mut stack: Vec<StackFrame> = Vec::new();
    let mut func_map: std::collections::HashMap<String, (u64, u64)> = std::collections::HashMap::new();
    let mut edges: Vec<(String, String, u64)> = Vec::new();

    let flush_frame = |frame: StackFrame, map: &mut std::collections::HashMap<String, (u64, u64)>| {
        if !frame.in_target || frame.symbol.is_empty() {
            return;
        }
        let self_samples = frame.inclusive.saturating_sub(frame.child_sum);
        let entry = map.entry(frame.symbol).or_insert((0, 0));
        entry.0 = entry.0.saturating_add(frame.inclusive);
        entry.1 = entry.1.saturating_add(self_samples);
    };

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("Call graph:") {
            in_call_graph = true;
            continue;
        }
        if in_call_graph
            && (trimmed.starts_with("Total number in stack")
                || trimmed.starts_with("Sort by top of stack")
                || trimmed.starts_with("Binary Images:"))
        {
            while let Some(top) = stack.pop() {
                flush_frame(top, &mut func_map);
            }
            in_call_graph = false;
            continue;
        }
        if !in_call_graph {
            continue;
        }
        if is_sample_thread_header(trimmed) {
            while let Some(top) = stack.pop() {
                flush_frame(top, &mut func_map);
            }
            continue;
        }
        let Some(parsed) = parse_sample_tree_line(line) else {
            continue;
        };
        while let Some(top) = stack.last() {
            if top.depth >= parsed.depth {
                let popped = stack.pop().unwrap();
                flush_frame(popped, &mut func_map);
            } else {
                break;
            }
        }
        let unknown_in_target = parsed.image == Some("<unknown binary>")
            && image_base.is_some()
            && parsed.pc_addr.is_some()
            && symtab.is_some_and(|st| {
                let base = image_base.unwrap();
                let pc = parsed.pc_addr.unwrap();
                pc.checked_sub(base)
                    .and_then(|off| st.text_vmaddr.checked_add(off))
                    .is_some_and(|vm| st.contains_code_addr(vm))
            });
        let in_target = unknown_in_target
            || match (binary_filter, parsed.image) {
                (Some(want), Some(img)) => img == want || img.ends_with(&format!("/{want}")),
                (Some(_), None) => true,
                (None, _) => true,
            };
        let resolved_sym: Option<String> = match parsed.symbol {
            Some(s) => Some(s.to_string()),
            None if in_target => symtab.and_then(|st| {
                let vm_addr = if let Some(off) = parsed.load_offset {
                    st.text_vmaddr.checked_add(off)?
                } else if let (Some(pc), Some(base)) = (parsed.pc_addr, image_base) {
                    st.text_vmaddr.checked_add(pc.checked_sub(base)?)?
                } else {
                    return None;
                };
                st.resolve(vm_addr, 0).map(str::to_string)
            }),
            None => None,
        };
        let has_sym = resolved_sym.is_some();
        let sym_str = resolved_sym.unwrap_or_default();
        if let Some(parent) = stack.last_mut() {
            parent.child_sum = parent.child_sum.saturating_add(parsed.count);
            if parent.in_target && in_target && !parent.symbol.is_empty() && has_sym {
                edges.push((parent.symbol.clone(), sym_str.clone(), parsed.count));
            }
        }
        stack.push(StackFrame {
            depth: parsed.depth,
            symbol: sym_str,
            in_target: in_target && has_sym,
            inclusive: parsed.count,
            child_sum: 0,
        });
    }
    while let Some(top) = stack.pop() {
        flush_frame(top, &mut func_map);
    }

    for (name, (inclusive, self_samples)) in func_map {
        let mut fp = FuncProfile::new(&name);
        fp.entry_count = inclusive;
        fp.total_samples = self_samples;
        prof.add_func(fp);
    }
    for (caller, callee, count) in edges {
        prof.record_call_edge(&caller, &callee, count, false);
    }
    prof.finalize();
    prof
}

// ---------------------------------------------------------------------------
// Zero-Dependency 64-bit Mach-O `LC_SYMTAB` Reader + PC-Sample Mapper
// ---------------------------------------------------------------------------

const MH_MAGIC_64: u32 = 0xFEED_FACF;
const LC_SYMTAB: u32 = 0x02;
const LC_SEGMENT_64: u32 = 0x19;
const N_EXT: u8 = 0x01;
const N_TYPE_MASK: u8 = 0x0E;
const N_SECT: u8 = 0x0E;
const N_STAB_MASK: u8 = 0xE0;
const SECTION_TYPE_MASK: u32 = 0xFF;
const S_REGULAR: u32 = 0x00;
const S_ATTR_PURE_INSTRUCTIONS: u32 = 0x8000_0000;
const S_ATTR_SOME_INSTRUCTIONS: u32 = 0x0000_0400;

/// Returns `true` for linker/assembler synthetic local labels (`ltmp*`, `GCC_except_table*`, etc.)
/// that sit inside code sections and would steal PC samples from their enclosing Rust/C function.
fn is_non_func_macho_label(raw_name: &str) -> bool {
    let s = raw_name.strip_prefix('_').unwrap_or(raw_name);
    s.starts_with("ltmp")
        || s.starts_with("l_anon")
        || s.starts_with("l_.str")
        || s.starts_with("l_switch")
        || s.starts_with("GCC_except_table")
        || s.starts_with("EH_frame")
        || s.starts_with("Lfunc_")
        || s.starts_with(".L")
        || s == "mh_execute_header"
        || s == "_mh_execute_header"
        || s == "mh_dylib_header"
        || s == "_mh_dylib_header"
}

/// Sorted Mach-O symbol table `(vm_addr, canonical_symbol_name)` for fast PC -> function mapping.
#[derive(Clone, Debug, Default)]
pub struct MachoSymtab {
    /// `__TEXT` segment virtual address (`0x1_0000_0000` on standard 64-bit Mach-O executables).
    pub text_vmaddr: u64,
    /// Executable `__TEXT` code section half-open ranges `[start, end)` (e.g. `__text`, `__text_cold`).
    /// Empty only for synthetic Mach-O headers lacking `LC_SEGMENT_64` section tables.
    pub code_ranges: Vec<(u64, u64)>,
    /// Sorted strictly ascending by `addr`.
    pub syms: Vec<(u64, String)>,
}

impl MachoSymtab {
    /// Returns `true` if `vm_addr` lies inside one of this binary's executable `__TEXT` code sections.
    pub fn contains_code_addr(&self, vm_addr: u64) -> bool {
        self.code_ranges.is_empty()
            || self.code_ranges.iter().any(|&(lo, hi)| vm_addr >= lo && vm_addr < hi)
    }

    /// Resolves a runtime PC (adjusted by `slide`) to its enclosing function symbol name.
    pub fn resolve(&self, pc: u64, slide: u64) -> Option<&str> {
        let target = pc.checked_sub(slide)?;
        if self.syms.is_empty() || !self.contains_code_addr(target) {
            return None;
        }
        let idx = self.syms.partition_point(|&(addr, _)| addr <= target);
        if idx == 0 {
            return None;
        }
        Some(self.syms[idx - 1].1.as_str())
    }
}

/// Parses 64-bit Mach-O `LC_SYMTAB` (restricted to executable `__TEXT` code sections such as `__text`
/// and `__text_cold` when `LC_SEGMENT_64` section headers are present) into a sorted [`MachoSymtab`].
pub fn parse_macho_symtab_bytes(bytes: &[u8]) -> Result<MachoSymtab, String> {
    if bytes.len() < 32 {
        return Err("Mach-O file too short".into());
    }
    let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    if magic != MH_MAGIC_64 {
        return Err(format!("not a 64-bit little-endian Mach-O binary (magic=0x{magic:08x})"));
    }
    let ncmds = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    let sizeofcmds = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
    let cmds_end = 32usize.saturating_add(sizeofcmds).min(bytes.len());

    let mut off = 32usize;
    let mut text_vmaddr: u64 = 0x1_0000_0000;
    let mut total_sects: usize = 0;
    let mut code_sects: Vec<u8> = Vec::new();
    let mut code_ranges: Vec<(u64, u64)> = Vec::new();
    let mut symoff = 0usize;
    let mut nsyms = 0usize;
    let mut stroff = 0usize;
    let mut strsize = 0usize;
    let mut found_symtab = false;

    for _ in 0..ncmds {
        if off + 8 > cmds_end {
            break;
        }
        let cmd = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        let cmdsize = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()) as usize;
        if cmdsize < 8 || off + cmdsize > cmds_end {
            break;
        }
        if cmd == LC_SEGMENT_64 && cmdsize >= 32 {
            let segname = &bytes[off + 8..off + 24];
            if segname.starts_with(b"__TEXT\0") {
                text_vmaddr = u64::from_le_bytes(bytes[off + 24..off + 32].try_into().unwrap());
            }
            if cmdsize >= 72 {
                let nsects = u32::from_le_bytes(bytes[off + 64..off + 68].try_into().unwrap()) as usize;
                let seg_end = off + cmdsize;
                for s in 0..nsects {
                    let sec_off = off + 72 + s * 80;
                    if sec_off + 80 > seg_end {
                        break;
                    }
                    total_sects += 1;
                    let sectname = &bytes[sec_off..sec_off + 16];
                    let s_segname = &bytes[sec_off + 16..sec_off + 32];
                    let addr = u64::from_le_bytes(bytes[sec_off + 32..sec_off + 40].try_into().unwrap());
                    let size = u64::from_le_bytes(bytes[sec_off + 40..sec_off + 48].try_into().unwrap());
                    let flags = u32::from_le_bytes(bytes[sec_off + 64..sec_off + 68].try_into().unwrap());
                    let is_regular = (flags & SECTION_TYPE_MASK) == S_REGULAR;
                    let is_code = is_regular
                        && s_segname.starts_with(b"__TEXT\0")
                        && ((flags & (S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS)) != 0
                            || sectname.starts_with(b"__text"));
                    if is_code {
                        if let Ok(sect_u8) = u8::try_from(total_sects) {
                            code_sects.push(sect_u8);
                        }
                        if size > 0 {
                            code_ranges.push((addr, addr.saturating_add(size)));
                        }
                    }
                }
            }
        } else if cmd == LC_SYMTAB && cmdsize >= 24 {
            symoff = u32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap()) as usize;
            nsyms = u32::from_le_bytes(bytes[off + 12..off + 16].try_into().unwrap()) as usize;
            stroff = u32::from_le_bytes(bytes[off + 16..off + 20].try_into().unwrap()) as usize;
            strsize = u32::from_le_bytes(bytes[off + 20..off + 24].try_into().unwrap()) as usize;
            found_symtab = true;
        }
        off += cmdsize;
    }

    if !found_symtab {
        return Err("Mach-O binary has no LC_SYMTAB load command".into());
    }
    let strtab = bytes
        .get(stroff..stroff.saturating_add(strsize))
        .ok_or_else(|| "Mach-O LC_SYMTAB string table out of bounds".to_string())?;
    let sym_bytes = bytes
        .get(symoff..symoff.saturating_add(nsyms.saturating_mul(16)))
        .ok_or_else(|| "Mach-O LC_SYMTAB symbol table out of bounds".to_string())?;

    let filter_sects = total_sects > 0 && !code_sects.is_empty();
    let mut ranked: Vec<(u64, u8, String)> = Vec::with_capacity(nsyms);
    for entry in sym_bytes.chunks_exact(16) {
        let n_strx = u32::from_le_bytes(entry[0..4].try_into().unwrap()) as usize;
        let n_type = entry[4];
        let n_sect = entry[5];
        let n_value = u64::from_le_bytes(entry[8..16].try_into().unwrap());
        if (n_type & N_STAB_MASK) != 0 || (n_type & N_TYPE_MASK) != N_SECT || n_sect == 0 || n_value == 0 {
            continue;
        }
        if filter_sects && !code_sects.contains(&n_sect) {
            continue;
        }
        if n_strx >= strtab.len() {
            continue;
        }
        let rest = &strtab[n_strx..];
        let end = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
        let Ok(raw_name) = std::str::from_utf8(&rest[..end]) else {
            continue;
        };
        if is_non_func_macho_label(raw_name) {
            continue;
        }
        let canon = canonical_symbol_name(raw_name);
        if !canon.is_empty() && !is_non_func_macho_label(canon) {
            // Prefer external symbols (`N_EXT`) over private aliases sharing the same address.
            let rank = if (n_type & N_EXT) != 0 { 0u8 } else { 1u8 };
            ranked.push((n_value, rank, canon.to_string()));
        }
    }
    ranked.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));
    ranked.dedup_by_key(|e| e.0);
    let syms = ranked.into_iter().map(|(addr, _, name)| (addr, name)).collect();
    code_ranges.sort_unstable();
    Ok(MachoSymtab { text_vmaddr, code_ranges, syms })
}

/// Reads a 64-bit Mach-O binary from disk and extracts its sorted [`MachoSymtab`].
pub fn read_macho_symtab_addrs(path: &Path) -> Result<MachoSymtab, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse_macho_symtab_bytes(&bytes)
}

fn parse_hex_addr(tok: &str) -> Option<u64> {
    let s = tok.trim().strip_prefix("0x").or_else(|| tok.trim().strip_prefix("0X"))?;
    u64::from_str_radix(s, 16).ok()
}

/// Maps raw PC samples & call edges (`0xADDR [count]` or `0xCALLER -> 0xCALLEE [count]`) against
/// `symtab` into a finalized [`ProfileData`].
pub fn parse_pc_samples_with_symtab(text: &str, symtab: &MachoSymtab, slide: u64) -> ProfileData {
    let mut prof = ProfileData::new();
    prof.flags |= FLAG_SAMPLE_BASED;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((lhs, rhs)) = line.split_once("->") {
            let mut rhs_parts = rhs.split_whitespace();
            let Some(callee_tok) = rhs_parts.next() else {
                continue;
            };
            let count = rhs_parts.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(1);
            if let (Some(caller_pc), Some(callee_pc)) = (parse_hex_addr(lhs), parse_hex_addr(callee_tok))
                && let Some(caller) = symtab.resolve(caller_pc, slide)
                && let Some(callee) = symtab.resolve(callee_pc, slide)
            {
                prof.record_call_edge(caller, callee, count, false);
            }
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(addr_tok) = parts.next() else {
            continue;
        };
        let count = parts.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(1);
        if let Some(pc) = parse_hex_addr(addr_tok)
            && let Some(sym) = symtab.resolve(pc, slide)
        {
            prof.record_sample(sym, count);
        }
    }
    prof.finalize();
    prof
}

// ---------------------------------------------------------------------------
// `concorde pgo-sample` CLI Subcommand
// ---------------------------------------------------------------------------

/// Parsed invocation options for `concorde pgo-sample`.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct PgoSampleArgs {
    pub out: Option<PathBuf>,
    pub duration_secs: u32,
    pub repeat: u32,
    pub repeat_explicit: bool,
    pub min_samples: u64,
    pub filter: Option<String>,
    pub from_sample: Option<PathBuf>,
    pub from_pcs: Option<PathBuf>,
    pub binary: Option<PathBuf>,
    pub slide: u64,
    pub merge_inputs: Vec<PathBuf>,
    pub inspect: Option<PathBuf>,
    pub cmd: Vec<String>,
}

pub fn parse_pgo_sample_args(args: &[String]) -> Result<PgoSampleArgs, String> {
    let mut out = PgoSampleArgs { duration_secs: 5, repeat: 1, ..Default::default() };
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" {
            out.cmd = args[i + 1..].to_vec();
            break;
        }
        match a {
            "-o" | "--out" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| format!("option `{a}` requires a path"))?;
                out.out = Some(PathBuf::from(v));
            }
            "--duration" => {
                i += 1;
                let v = args.get(i).ok_or("option `--duration` requires seconds")?;
                out.duration_secs = v.parse::<u32>().map_err(|_| format!("invalid `--duration`: `{v}`"))?.max(1);
            }
            "--repeat" => {
                i += 1;
                let v = args.get(i).ok_or("option `--repeat` requires a shot count")?;
                out.repeat = v.parse::<u32>().map_err(|_| format!("invalid `--repeat`: `{v}`"))?.max(1);
                out.repeat_explicit = true;
            }
            "--min-samples" => {
                i += 1;
                let v = args.get(i).ok_or("option `--min-samples` requires a sample count")?;
                out.min_samples = v.parse::<u64>().map_err(|_| format!("invalid `--min-samples`: `{v}`"))?;
            }
            "--filter" => {
                i += 1;
                let v = args.get(i).ok_or("option `--filter` requires an image name")?;
                out.filter = Some(v.clone());
            }
            "--from-sample" => {
                i += 1;
                let v = args.get(i).ok_or("option `--from-sample` requires a file path")?;
                out.from_sample = Some(PathBuf::from(v));
            }
            "--from-pcs" => {
                i += 1;
                let v = args.get(i).ok_or("option `--from-pcs` requires a file path")?;
                out.from_pcs = Some(PathBuf::from(v));
            }
            "--binary" => {
                i += 1;
                let v = args.get(i).ok_or("option `--binary` requires a Mach-O path")?;
                out.binary = Some(PathBuf::from(v));
            }
            "--slide" => {
                i += 1;
                let v = args.get(i).ok_or("option `--slide` requires a hex offset")?;
                out.slide = parse_hex_addr(v)
                    .or_else(|| v.parse::<u64>().ok())
                    .ok_or_else(|| format!("invalid `--slide`: `{v}`"))?;
            }
            "--merge" => {
                i += 1;
                let v = args.get(i).ok_or("option `--merge` requires a `.ccprof` path")?;
                out.merge_inputs.push(PathBuf::from(v));
            }
            "--inspect" => {
                i += 1;
                let v = args.get(i).ok_or("option `--inspect` requires a `.ccprof` path")?;
                out.inspect = Some(PathBuf::from(v));
            }
            _ => {
                if let Some(v) = a.strip_prefix("--out=") {
                    out.out = Some(PathBuf::from(v));
                } else if let Some(v) = a.strip_prefix("--duration=") {
                    out.duration_secs = v.parse::<u32>().map_err(|_| format!("invalid `--duration`: `{v}`"))?.max(1);
                } else if let Some(v) = a.strip_prefix("--repeat=") {
                    out.repeat = v.parse::<u32>().map_err(|_| format!("invalid `--repeat`: `{v}`"))?.max(1);
                    out.repeat_explicit = true;
                } else if let Some(v) = a.strip_prefix("--min-samples=") {
                    out.min_samples = v.parse::<u64>().map_err(|_| format!("invalid `--min-samples`: `{v}`"))?;
                } else if let Some(v) = a.strip_prefix("--filter=") {
                    out.filter = Some(v.to_string());
                } else if let Some(v) = a.strip_prefix("--from-sample=") {
                    out.from_sample = Some(PathBuf::from(v));
                } else if let Some(v) = a.strip_prefix("--from-pcs=") {
                    out.from_pcs = Some(PathBuf::from(v));
                } else if let Some(v) = a.strip_prefix("--binary=") {
                    out.binary = Some(PathBuf::from(v));
                } else if let Some(v) = a.strip_prefix("--merge=") {
                    out.merge_inputs.push(PathBuf::from(v));
                } else if let Some(v) = a.strip_prefix("--inspect=") {
                    out.inspect = Some(PathBuf::from(v));
                } else {
                    return Err(format!("unrecognized `pgo-sample` option: `{a}`"));
                }
            }
        }
        i += 1;
    }
    Ok(out)
}

fn exclusive_self_samples(prof: &ProfileData) -> (u64, usize) {
    let mut self_sum = 0u64;
    let mut unique_self_fns = 0usize;
    for fp in &prof.funcs {
        if fp.total_samples > 0 {
            self_sum = self_sum.saturating_add(fp.total_samples);
            unique_self_fns += 1;
        }
    }
    (self_sum, unique_self_fns)
}

fn format_profile_summary(prof: &ProfileData) -> String {
    let mut top: Vec<&FuncProfile> = prof.funcs.iter().collect();
    top.sort_unstable_by(|a, b| {
        b.total_samples
            .cmp(&a.total_samples)
            .then_with(|| b.entry_count.cmp(&a.entry_count))
            .then_with(|| a.name.cmp(&b.name))
    });
    let total_edges: usize = prof.funcs.iter().map(|f| f.call_edges.len()).sum();
    let (self_samples, unique_self_fns) = exclusive_self_samples(prof);
    let mut s = format!(
        "ccprof v{}: {} functions ({} on-CPU), {} call edges, {} total samples \
         ({} self, hot >= {}, cold <= {})\n",
        prof.version,
        prof.funcs.len(),
        unique_self_fns,
        total_edges,
        prof.total_samples,
        self_samples,
        prof.hot_threshold_samples,
        prof.cold_threshold_samples
    );
    for fp in top.iter().take(10) {
        s.push_str(&format!(
            "  {:>8} self | {:>8} incl | {}\n",
            fp.total_samples, fp.entry_count, fp.name
        ));
    }
    s
}

/// Resolves a command executable path directly or via `$PATH` so `read_macho_symtab_addrs` finds it.
fn resolve_executable_path(cmd: &Path) -> Option<PathBuf> {
    if cmd.is_file() {
        return Some(cmd.to_path_buf());
    }
    if cmd.components().count() == 1
        && let Some(paths) = std::env::var_os("PATH")
    {
        for dir in std::env::split_paths(&paths) {
            let cand = dir.join(cmd);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

/// Executes `concorde pgo-sample ...`.
pub fn run_pgo_sample_cli(args: &[String]) -> Result<(), String> {
    let opts = parse_pgo_sample_args(args)?;
    if let Some(inspect_path) = &opts.inspect {
        let prof = load_ccprof(inspect_path)?;
        print!("{}", format_profile_summary(&prof));
        return Ok(());
    }
    let out_path = opts.out.as_deref().ok_or_else(|| {
        "usage: concorde pgo-sample --out <file.ccprof> [--duration <sec>] [--filter <bin>] -- <cmd> [args...]"
            .to_string()
    })?;

    let mut shots_run = 0u32;
    let mut collected = if let Some(sample_path) = &opts.from_sample {
        let text = std::fs::read_to_string(sample_path)
            .map_err(|e| format!("{}: {e}", sample_path.display()))?;
        let symtab = opts.binary.as_deref().and_then(|b| read_macho_symtab_addrs(b).ok());
        parse_macos_sample_output_with_symtab(&text, opts.filter.as_deref(), symtab.as_ref())
    } else if let Some(pcs_path) = &opts.from_pcs {
        let bin_path = opts
            .binary
            .as_deref()
            .ok_or("`--from-pcs` requires `--binary <macho-binary>`")?;
        let symtab = read_macho_symtab_addrs(bin_path)?;
        let text = std::fs::read_to_string(pcs_path)
            .map_err(|e| format!("{}: {e}", pcs_path.display()))?;
        parse_pc_samples_with_symtab(&text, &symtab, opts.slide)
    } else if !opts.cmd.is_empty() {
        let bin_path = Path::new(&opts.cmd[0]);
        let bin_name = opts.filter.clone().or_else(|| {
            bin_path.file_name().and_then(|n| n.to_str()).map(str::to_string)
        });
        let resolved_bin = opts.binary.clone().or_else(|| resolve_executable_path(bin_path));
        // Parse Mach-O `LC_SYMTAB` once and reuse across all `--repeat` shots.
        let symtab = resolved_bin.as_deref().and_then(|b| read_macho_symtab_addrs(b).ok());
        let max_shots = if opts.repeat_explicit {
            opts.repeat.max(1)
        } else if opts.min_samples > 0 {
            16
        } else {
            1
        };
        let dur = opts.duration_secs.to_string();
        let mut merged = ProfileData::new();
        merged.flags |= FLAG_SAMPLE_BASED;
        for shot in 0..max_shots {
            let tmp_sample = std::env::temp_dir().join(format!(
                "concorde-pgo-sample-{}-{shot}-{}.txt",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos())
            ));
            let mut child = std::process::Command::new(&opts.cmd[0])
                .args(&opts.cmd[1..])
                .spawn()
                .map_err(|e| format!("failed to spawn `{}`: {e}", opts.cmd[0]))?;
            let pid = child.id().to_string();
            let sample_out = std::process::Command::new("/usr/bin/sample")
                .args([&pid, &dur, "1", "-mayDie", "-file"])
                .arg(&tmp_sample)
                .output()
                .map_err(|e| {
                    let _ = child.wait();
                    format!("failed to run `/usr/bin/sample`: {e}")
                })?;
            let _ = child.wait();
            let text = match std::fs::read_to_string(&tmp_sample) {
                Ok(s) => {
                    let _ = std::fs::remove_file(&tmp_sample);
                    s
                }
                Err(_) => {
                    let _ = std::fs::remove_file(&tmp_sample);
                    String::from_utf8_lossy(&sample_out.stdout).into_owned()
                }
            };
            if text.trim().is_empty() && !sample_out.status.success() {
                if shots_run > 0 {
                    break;
                }
                let err = String::from_utf8_lossy(&sample_out.stderr);
                return Err(format!("`/usr/bin/sample` failed ({}): {}", sample_out.status, err.trim()));
            }
            let shot_prof = parse_macos_sample_output_with_symtab(&text, bin_name.as_deref(), symtab.as_ref());
            merged.merge(&shot_prof);
            shots_run += 1;
            if opts.min_samples > 0 && exclusive_self_samples(&merged).0 >= opts.min_samples {
                break;
            }
        }
        merged.finalize();
        merged
    } else if !opts.merge_inputs.is_empty() {
        ProfileData::new()
    } else {
        return Err(
            "expected `-- <cmd> [args...]`, `--from-sample <file>`, `--from-pcs <file>`, or `--merge <file>`"
                .into(),
        );
    };

    if !opts.merge_inputs.is_empty() {
        let mut all = vec![collected];
        for mpath in &opts.merge_inputs {
            all.push(load_ccprof(mpath)?);
        }
        collected = merge_profiles(all.iter());
    }
    save_ccprof(&mut collected, out_path)?;
    if shots_run > 1 {
        print!("wrote {} ({shots_run} shots) -> {}", out_path.display(), format_profile_summary(&collected));
    } else {
        print!("wrote {} -> {}", out_path.display(), format_profile_summary(&collected));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_FIXTURE: &str = "\
Analysis of sampling mybin (pid 12345) every 1 millisecond
Call graph:
    2000 Thread_99999   DispatchQueue_1: com.apple.main-thread
    + 2000 start  (in dyld) + 2840  [0x190001000]
    +   1950 _main  (in mybin) + 48  [0x100003f20]
    +     1500 _hot_kernel  (in mybin) + 120  [0x100004010]
    +       400 _leaf_mul  (in mybin) + 16  [0x100004200]
    +     300 _cold_setup  (in mybin) + 24  [0x100004500]
    +   50 _malloc  (in libsystem_malloc.dylib) + 12  [0x191000010]

Total number in stack (recursive counted multiple, when >=5):
";

    #[test]
    fn parse_macos_sample_call_tree_inclusive_exclusive_and_edges() {
        let prof = parse_macos_sample_output(SAMPLE_FIXTURE, Some("mybin"));
        // System images (`dyld`, `libsystem_malloc.dylib`) filtered out; target binary symbols retained.
        assert!(prof.func("start").is_none());
        assert!(prof.func("malloc").is_none());

        let main_fp = prof.func("main").expect("main profile");
        assert_eq!(main_fp.entry_count, 1950);
        // 1950 - (1500 + 300) = 150 exclusive self samples
        assert_eq!(main_fp.total_samples, 150);

        let hot_fp = prof.func("hot_kernel").expect("hot_kernel profile");
        assert_eq!(hot_fp.entry_count, 1500);
        // 1500 - 400 = 1100 exclusive self samples
        assert_eq!(hot_fp.total_samples, 1100);

        let leaf_fp = prof.func("leaf_mul").expect("leaf_mul profile");
        assert_eq!(leaf_fp.entry_count, 400);
        assert_eq!(leaf_fp.total_samples, 400);

        // Call edges recorded cleanly.
        assert_eq!(prof.call_edge_count("main", "hot_kernel"), 1500);
        assert_eq!(prof.call_edge_count("main", "cold_setup"), 300);
        assert_eq!(prof.call_edge_count("hot_kernel", "leaf_mul"), 400);
    }

    #[test]
    fn ccprof_save_load_roundtrip_and_merge() {
        let dir = std::env::temp_dir().join(format!("concorde-pgo-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let p1_path = dir.join("run1.ccprof");
        let mut p1 = parse_macos_sample_output(SAMPLE_FIXTURE, Some("mybin"));
        save_ccprof(&mut p1, &p1_path).expect("save_ccprof");

        let loaded = load_ccprof(&p1_path).expect("load_ccprof");
        assert_eq!(loaded, p1);

        let merged = merge_profiles([&p1, &loaded]);
        assert_eq!(merged.func("hot_kernel").unwrap().total_samples, 2200);
        assert_eq!(merged.call_edge_count("hot_kernel", "leaf_mul"), 800);

        // Corrupt the file -> `load_ccprof` must reject cleanly.
        let mut raw = std::fs::read(&p1_path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0x55;
        std::fs::write(&p1_path, &raw).unwrap();
        assert!(load_ccprof(&p1_path).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn macho_symtab_parser_and_pc_sample_mapping() {
        // Synthesize a minimal valid 64-bit Mach-O header + LC_SYMTAB + 2 nlist_64 entries + string table.
        let strtab = b"\0_fn_alpha\0_fn_beta\0";
        let symoff = 32u32 + 24u32;
        let stroff = symoff + 32u32;
        let mut bin = Vec::new();
        // mach_header_64 (32 bytes)
        bin.extend_from_slice(&MH_MAGIC_64.to_le_bytes());
        bin.extend_from_slice(&0x0100_000Cu32.to_le_bytes()); // CPU_TYPE_ARM64
        bin.extend_from_slice(&0u32.to_le_bytes());
        bin.extend_from_slice(&2u32.to_le_bytes()); // MH_EXECUTE
        bin.extend_from_slice(&1u32.to_le_bytes()); // ncmds = 1
        bin.extend_from_slice(&24u32.to_le_bytes()); // sizeofcmds = 24
        bin.extend_from_slice(&0u32.to_le_bytes());
        bin.extend_from_slice(&0u32.to_le_bytes());
        // LC_SYMTAB (24 bytes)
        bin.extend_from_slice(&LC_SYMTAB.to_le_bytes());
        bin.extend_from_slice(&24u32.to_le_bytes());
        bin.extend_from_slice(&symoff.to_le_bytes());
        bin.extend_from_slice(&2u32.to_le_bytes()); // nsyms = 2
        bin.extend_from_slice(&stroff.to_le_bytes());
        bin.extend_from_slice(&(strtab.len() as u32).to_le_bytes());
        // nlist_64 #0: _fn_alpha @ 0x100004000
        bin.extend_from_slice(&1u32.to_le_bytes()); // n_strx
        bin.push(N_SECT | 0x01); // N_SECT | N_EXT
        bin.push(1); // n_sect = 1
        bin.extend_from_slice(&0u16.to_le_bytes());
        bin.extend_from_slice(&0x1_0000_4000u64.to_le_bytes());
        // nlist_64 #1: _fn_beta @ 0x100004100
        bin.extend_from_slice(&11u32.to_le_bytes()); // n_strx
        bin.push(N_SECT | 0x01);
        bin.push(1);
        bin.extend_from_slice(&0u16.to_le_bytes());
        bin.extend_from_slice(&0x1_0000_4100u64.to_le_bytes());
        // strtab
        bin.extend_from_slice(strtab);

        let symtab = parse_macho_symtab_bytes(&bin).expect("parse_macho_symtab_bytes");
        assert_eq!(symtab.syms.len(), 2);
        assert_eq!(symtab.resolve(0x1_0000_4024, 0), Some("fn_alpha"));
        assert_eq!(symtab.resolve(0x1_0000_4140, 0), Some("fn_beta"));
        assert_eq!(symtab.resolve(0x1_0000_5140, 0x1000), Some("fn_beta"));

        let pcs = "\
            0x100004010 50\n\
            0x100004120 120\n\
            0x100004020 -> 0x100004104 35\n";
        let prof = parse_pc_samples_with_symtab(pcs, &symtab, 0);
        assert_eq!(prof.func("fn_alpha").unwrap().total_samples, 50);
        assert_eq!(prof.func("fn_beta").unwrap().total_samples, 120);
        assert_eq!(prof.call_edge_count("fn_alpha", "fn_beta"), 35);
    }

    #[test]
    fn active_profile_guard_installs_and_clears_cleanly() {
        let dir = std::env::temp_dir().join(format!("concorde-pgo-guard-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("guard.ccprof");
        let mut p = parse_macos_sample_output(SAMPLE_FIXTURE, Some("mybin"));
        save_ccprof(&mut p, &path).expect("save");
        {
            let (_guard, arc) = ActiveProfileGuard::install_from_path(Some(&path)).expect("install");
            assert!(arc.is_some());
            let active = concorde_opt::pgo_profile::active_profile().expect("active");
            assert_eq!(active.func("hot_kernel").unwrap().total_samples, 1100);
        }
        // Guard dropped -> explicit profile cleared.
        assert!(concorde_opt::pgo_profile::active_profile().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pgo_sample_cli_arg_parsing() {
        let args: Vec<String> = [
            "--out",
            "/tmp/app.ccprof",
            "--duration",
            "10",
            "--repeat",
            "4",
            "--min-samples=5000",
            "--filter",
            "myapp",
            "--",
            "./myapp",
            "--bench",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let parsed = parse_pgo_sample_args(&args).expect("parse_pgo_sample_args");
        assert_eq!(parsed.out, Some(PathBuf::from("/tmp/app.ccprof")));
        assert_eq!(parsed.duration_secs, 10);
        assert_eq!(parsed.repeat, 4);
        assert!(parsed.repeat_explicit);
        assert_eq!(parsed.min_samples, 5000);
        assert_eq!(parsed.filter.as_deref(), Some("myapp"));
        assert_eq!(parsed.cmd, vec!["./myapp".to_string(), "--bench".to_string()]);
        let prof = parse_macos_sample_output(SAMPLE_FIXTURE, Some("mybin"));
        let summary = format_profile_summary(&prof);
        assert!(summary.contains("on-CPU"), "{summary}");
        assert!(summary.contains("self, hot >="), "{summary}");
    }

    #[test]
    fn parse_macos_sample_resolves_unknown_frames_via_macho_symtab() {
        let sample_dsym_free = "\
Call graph:
    600 Thread_12345   DispatchQueue_1: com.apple.main-thread
    + 600 start  (in dyld) + 2840  [0x190001000]
    +   580 ???  (in conc_pgo_long)  load address 0x102ea0000 + 0x27010  [0x102ec7010]
    +     560 ???  (in conc_pgo_long)  load address 0x102ea0000 + 0x27420  [0x102ec7420]
    +       400 ???  (in conc_pgo_long)  load address 0x102ea0000 + 0x27818  [0x102ec7818]
    +       20 ???  (in conc_pgo_long)  load address 0x102ea0000 + 0x27c08  [0x102ec7c08]

Binary Images:
       0x102ea0000 -        0x102ee0000 +conc_pgo_long (0) /tmp/conc_pgo_long
";
        let symtab = MachoSymtab {
            text_vmaddr: 0x1_0000_0000,
            code_ranges: vec![(0x1_0002_7000, 0x1_0002_8000)],
            syms: vec![
                (0x1_0002_7000, "_RNvC3pgo4main".into()),
                (0x1_0002_7400, "_RNvC3pgo9eval_step".into()),
                (0x1_0002_7800, "_RNvXC3pgoNtB2_7FastAddNtB2_2Op5apply".into()),
                (0x1_0002_7c00, "_RNvC3pgo14cold_slow_path".into()),
            ],
        };
        let prof = parse_macos_sample_output_with_symtab(sample_dsym_free, Some("conc_pgo_long"), Some(&symtab));
        assert_eq!(prof.funcs.len(), 4);
        assert_eq!(prof.func("_RNvC3pgo4main").unwrap().entry_count, 580);
        assert_eq!(prof.func("_RNvC3pgo9eval_step").unwrap().entry_count, 560);
        assert_eq!(prof.func("_RNvC3pgo9eval_step").unwrap().total_samples, 140);
        assert_eq!(prof.func("_RNvXC3pgoNtB2_7FastAddNtB2_2Op5apply").unwrap().total_samples, 400);
        assert_eq!(prof.func("_RNvC3pgo14cold_slow_path").unwrap().total_samples, 20);
        assert_eq!(prof.call_edge_count("_RNvC3pgo9eval_step", "_RNvXC3pgoNtB2_7FastAddNtB2_2Op5apply"), 400);
        assert_eq!(prof.call_edge_count("_RNvC3pgo9eval_step", "_RNvC3pgo14cold_slow_path"), 20);
    }

    #[test]
    fn macho_symtab_includes_text_and_text_cold_and_filters_data_stubs_and_ltmp() {
        fn pad16(s: &[u8]) -> [u8; 16] {
            let mut b = [0u8; 16];
            b[..s.len().min(16)].copy_from_slice(&s[..s.len().min(16)]);
            b
        }
        fn push_section(
            out: &mut Vec<u8>,
            sect: &[u8],
            seg: &[u8],
            addr: u64,
            size: u64,
            flags: u32,
        ) {
            out.extend_from_slice(&pad16(sect));
            out.extend_from_slice(&pad16(seg));
            out.extend_from_slice(&addr.to_le_bytes());
            out.extend_from_slice(&size.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes()); // offset
            out.extend_from_slice(&4u32.to_le_bytes()); // align
            out.extend_from_slice(&0u32.to_le_bytes()); // reloff
            out.extend_from_slice(&0u32.to_le_bytes()); // nreloc
            out.extend_from_slice(&flags.to_le_bytes());
            out.extend_from_slice(&[0u8; 12]);
        }
        fn push_nlist(out: &mut Vec<u8>, strx: u32, n_type: u8, n_sect: u8, n_value: u64) {
            out.extend_from_slice(&strx.to_le_bytes());
            out.push(n_type);
            out.push(n_sect);
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&n_value.to_le_bytes());
        }

        // Sections: 1=__TEXT,__text, 2=__TEXT,__text_cold, 3=__TEXT,__stubs, 4=__TEXT,__const, 5=__DATA,__data
        let text_seg_size = (72 + 4 * 80) as u32;
        let data_seg_size = (72 + 80) as u32;
        let symtab_cmd_size = 24u32;
        let sizeofcmds = text_seg_size + data_seg_size + symtab_cmd_size;
        let symoff = 32u32 + sizeofcmds;

        let mut strtab = vec![0u8];
        let mut add_str = |s: &str| -> u32 {
            let off = strtab.len() as u32;
            strtab.extend_from_slice(s.as_bytes());
            strtab.push(0);
            off
        };
        let s_ltmp = add_str("ltmp0");
        let s_hot = add_str("__RNvC5rustc7hot_fn");
        let s_local_alias = add_str("_local_alias");
        let s_cold = add_str("__RNvC5rustc7cold_fn");
        let s_const = add_str("_CONST_TABLE");
        let s_data = add_str("_GLOBAL_DATA");
        let s_stub = add_str("_dyld_stub");

        let mut syms = Vec::new();
        // Same addr tie: local alias + ltmp0 vs external _RNvC5rustc7hot_fn -> hot_fn must win!
        push_nlist(&mut syms, s_ltmp, N_SECT, 1, 0x1_0000_4000);
        push_nlist(&mut syms, s_local_alias, N_SECT, 1, 0x1_0000_4000);
        push_nlist(&mut syms, s_hot, N_SECT | N_EXT, 1, 0x1_0000_4000);
        // Mid-function ltmp label must be dropped so PCs after it still resolve to hot_fn.
        push_nlist(&mut syms, s_ltmp, N_SECT, 1, 0x1_0000_4080);
        // Cold function in __TEXT,__text_cold (section 2) MUST be kept!
        push_nlist(&mut syms, s_cold, N_SECT | N_EXT, 2, 0x1_0002_0000);
        // Stub / const / data symbols MUST be filtered out.
        push_nlist(&mut syms, s_stub, N_SECT | N_EXT, 3, 0x1_0003_0000);
        push_nlist(&mut syms, s_const, N_SECT | N_EXT, 4, 0x1_0003_1000);
        push_nlist(&mut syms, s_data, N_SECT | N_EXT, 5, 0x1_0004_0000);

        let nsyms = (syms.len() / 16) as u32;
        let stroff = symoff + syms.len() as u32;

        let mut bin = Vec::new();
        bin.extend_from_slice(&MH_MAGIC_64.to_le_bytes());
        bin.extend_from_slice(&0x0100_000Cu32.to_le_bytes());
        bin.extend_from_slice(&0u32.to_le_bytes());
        bin.extend_from_slice(&2u32.to_le_bytes());
        bin.extend_from_slice(&3u32.to_le_bytes()); // ncmds = 3
        bin.extend_from_slice(&sizeofcmds.to_le_bytes());
        bin.extend_from_slice(&0u32.to_le_bytes());
        bin.extend_from_slice(&0u32.to_le_bytes());

        // LC_SEGMENT_64 __TEXT
        bin.extend_from_slice(&LC_SEGMENT_64.to_le_bytes());
        bin.extend_from_slice(&text_seg_size.to_le_bytes());
        bin.extend_from_slice(&pad16(b"__TEXT"));
        bin.extend_from_slice(&0x1_0000_0000u64.to_le_bytes()); // vmaddr
        bin.extend_from_slice(&0x0004_0000u64.to_le_bytes()); // vmsize
        bin.extend_from_slice(&0u64.to_le_bytes()); // fileoff
        bin.extend_from_slice(&0x0004_0000u64.to_le_bytes()); // filesize
        bin.extend_from_slice(&5u32.to_le_bytes()); // maxprot
        bin.extend_from_slice(&5u32.to_le_bytes()); // initprot
        bin.extend_from_slice(&4u32.to_le_bytes()); // nsects = 4
        bin.extend_from_slice(&0u32.to_le_bytes()); // flags
        let code_flags = S_REGULAR | S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS;
        push_section(&mut bin, b"__text", b"__TEXT", 0x1_0000_4000, 0x1000, code_flags);
        push_section(&mut bin, b"__text_cold", b"__TEXT", 0x1_0002_0000, 0x2000, code_flags);
        push_section(&mut bin, b"__stubs", b"__TEXT", 0x1_0003_0000, 0x400, 0x08 | S_ATTR_PURE_INSTRUCTIONS);
        push_section(&mut bin, b"__const", b"__TEXT", 0x1_0003_1000, 0x400, S_REGULAR);

        // LC_SEGMENT_64 __DATA
        bin.extend_from_slice(&LC_SEGMENT_64.to_le_bytes());
        bin.extend_from_slice(&data_seg_size.to_le_bytes());
        bin.extend_from_slice(&pad16(b"__DATA"));
        bin.extend_from_slice(&0x1_0004_0000u64.to_le_bytes());
        bin.extend_from_slice(&0x0001_0000u64.to_le_bytes());
        bin.extend_from_slice(&0u64.to_le_bytes());
        bin.extend_from_slice(&0u64.to_le_bytes());
        bin.extend_from_slice(&3u32.to_le_bytes());
        bin.extend_from_slice(&3u32.to_le_bytes());
        bin.extend_from_slice(&1u32.to_le_bytes());
        bin.extend_from_slice(&0u32.to_le_bytes());
        push_section(&mut bin, b"__data", b"__DATA", 0x1_0004_0000, 0x400, S_REGULAR);

        // LC_SYMTAB
        bin.extend_from_slice(&LC_SYMTAB.to_le_bytes());
        bin.extend_from_slice(&symtab_cmd_size.to_le_bytes());
        bin.extend_from_slice(&symoff.to_le_bytes());
        bin.extend_from_slice(&nsyms.to_le_bytes());
        bin.extend_from_slice(&stroff.to_le_bytes());
        bin.extend_from_slice(&(strtab.len() as u32).to_le_bytes());
        bin.extend_from_slice(&syms);
        bin.extend_from_slice(&strtab);

        let st = parse_macho_symtab_bytes(&bin).expect("parse_macho_symtab_bytes");
        assert_eq!(st.code_ranges, vec![(0x1_0000_4000, 0x1_0000_5000), (0x1_0002_0000, 0x1_0002_2000)]);
        assert_eq!(st.syms.len(), 2);
        assert_eq!(st.resolve(0x1_0000_4090, 0), Some("RNvC5rustc7hot_fn"));
        assert_eq!(st.resolve(0x1_0002_0120, 0), Some("RNvC5rustc7cold_fn"));
        // Out-of-code-range addresses (__stubs, __const, __DATA) must NOT falsely resolve!
        assert_eq!(st.resolve(0x1_0003_0010, 0), None);
        assert_eq!(st.resolve(0x1_0003_1010, 0), None);
        assert_eq!(st.resolve(0x1_0004_0010, 0), None);
    }

    #[test]
    fn parse_macos_sample_multithreaded_workers_and_thread_symbol_name() {
        let mt_sample = "\
Analysis of sampling rustc_main (pid 4242) every 1 millisecond
Call graph:
    1000 Thread_10001   DispatchQueue_1: com.apple.main-thread
    + 1000 start  (in dyld) + 2840  [0x190001000]
    +   900 ???  (in rustc_main)  load address 0x104000000 + 0x4010  [0x104004010]
    +     700 ???  (in rustc_main)  load address 0x104000000 + 0x4420  [0x104004420]
    1000 Thread_10002: rayon-worker-1
    + 1000 _pthread_start  (in libsystem_pthread.dylib) + 136  [0x190002000]
    +   950 _Thread_worker_entry  (in rustc_main) + 16  [0x104004810]
    +     800 ???  (in rustc_main)  load address 0x104000000 + 0x4420  [0x104004420]
    +       300 ???  (in <unknown binary>)  [0x104020040]
    1000 Thread_10003: rayon-worker-2
    + 1000 _pthread_start  (in libsystem_pthread.dylib) + 136  [0x190002000]
    +   920 ???  (in rustc_main)  load address 0x104000000 + 0x4420  [0x104004420]

Binary Images:
    # header noise line must not abort Binary Images scan
       0x104000000 -        0x104100000 +rustc_main (0) <UUID> /tmp/rustc_main
";
        let symtab = MachoSymtab {
            text_vmaddr: 0x1_0000_0000,
            code_ranges: vec![(0x1_0000_4000, 0x1_0000_5000), (0x1_0002_0000, 0x1_0002_1000)],
            syms: vec![
                (0x1_0000_4000, "_RNvC5rustc4main".into()),
                (0x1_0000_4400, "_RNvC5rustc8type_chk".into()),
                (0x1_0000_4800, "Thread_worker_entry".into()),
                (0x1_0002_0000, "_RNvC5rustc9cold_diag".into()),
            ],
        };
        let prof = parse_macos_sample_output_with_symtab(mt_sample, Some("rustc_main"), Some(&symtab));
        // `type_chk` ran across all 3 threads: 700 + 800 + 920 = 2420 incl; (700 + 500 + 920) = 2120 self!
        let tc = prof.func("_RNvC5rustc8type_chk").expect("type_chk");
        assert_eq!(tc.entry_count, 2420);
        assert_eq!(tc.total_samples, 2120);
        // Symbol containing `Thread_` was NOT mistaken for a thread header!
        let we = prof.func("Thread_worker_entry").expect("Thread_worker_entry");
        assert_eq!(we.entry_count, 950);
        assert_eq!(we.total_samples, 150);
        assert_eq!(prof.call_edge_count("Thread_worker_entry", "_RNvC5rustc8type_chk"), 800);
        // `<unknown binary>` frame inside `__text_cold` resolved via Binary Images base + symtab!
        let cold = prof.func("_RNvC5rustc9cold_diag").expect("cold_diag");
        assert_eq!(cold.total_samples, 300);
        assert_eq!(prof.call_edge_count("_RNvC5rustc8type_chk", "_RNvC5rustc9cold_diag"), 300);
    }
}
