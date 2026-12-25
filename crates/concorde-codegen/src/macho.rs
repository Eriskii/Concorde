//! CPU side of the Mach-O writer: builds the position-independent "static image" (headers, chained fixups,
//! CodeDirectory header, GOT, data) plus patch/region tables. Every field that depends on the code size is a patch
//! `value = addend + layout[field]` applied on the GPU (`cg_image_patch`), and each region is copied to
//! `layout[field] + addend` by `cg_image_copy`. See `IR.md` for the layout.

use crate::cpu::par_chunks;
use crate::ir::ModuleBuf;
use crate::macho_fixups::{DataPlan, ImportTable, PAGE, import_table, par_copy_bytes, plan_data};
use crate::opcodes::*;
use crate::strip::Funcs;

pub const IDENT_MAX: usize = 48;

pub struct Image {
    pub blob: Vec<u8>,
    /// `{src_off, len, field, addend}`
    pub regions: Vec<[u32; 4]>,
    /// `{blob_off, width | big_endian << 8, field, addend}`
    pub patches: Vec<[u32; 4]>,
    pub text_off: u32,
    pub ro_pad: u32,
    pub data_pad: u32,
    pub fixups_len: u32,
    /// Bytes of `__LINKEDIT` before the code signature: the fixups, the symbol table and its strings.
    pub le_len: u32,
    pub hash_off: u32,
    /// Bytes of the `__DATA_CONST` segment (the GOT, 8 bytes per import, in whole 16 KiB pages; at least one page).
    pub got_size: u32,
    /// Rebase records for `cg_reloc` (see `macho_fixups`), and the TLV descriptor offset inside `__DATA` (a layout
    /// input written to `L[LF_TVARS_REL]` before the emit stage).
    pub relocs: Vec<[u32; 4]>,
    pub tvars_rel: u32,
    /// Code-offset records for `cg_unwind`: the unwind tables' (`unwind::Plan::recs`; none without a personality), then
    /// the symbols' addresses (`unwind::R_SYM`).
    pub unwind_recs: Vec<[u32; 4]>,
    /// Why the image cannot be made (a landing pad naming a block that does not exist); both back ends fail with it.
    pub error: Option<String>,
}

/// The ids the image itself reads tables with: the entry function (when `require_entry`), the personality and the
/// functions statics point at must exist (each back end fails with the same message otherwise).
pub fn check_ids_opt(m: &ModuleBuf, require_entry: bool) -> Result<(), String> {
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let ok = |f: u32| {
        ffo.get(f as usize).is_some_and(|&o| (o as usize) < m.n_ops)
            || m.native_fns.get(f as usize).is_some_and(Option::is_some)
    };
    if require_entry && !ok(m.entry_func) {
        return Err(format!("codegen error: the entry function {} does not exist", m.entry_func));
    }
    if let Some((f, _)) = m.personality
        && !ok(f.0)
    {
        return Err(format!("codegen error: the personality function {} does not exist", f.0));
    }
    if let Some(r) = m.relocs.iter().find(|r| matches!(r.target, crate::ir::RelocTarget::Func(f) if !ok(f.0))) {
        return Err(format!(
            "codegen error: the static at data offset {} points at a function that does not exist",
            r.at
        ));
    }
    if let Some((name, f)) = m.exports.iter().find(|(_, f)| !ok(*f)) {
        return Err(format!("codegen error: the exported function {name} ({f}) does not exist"));
    }
    Ok(())
}

/// The ids the image itself reads tables with: the entry function, the personality and the functions statics point
/// at must exist (each back end fails with the same message otherwise; ops are checked where they are emitted).
pub fn check_ids(m: &ModuleBuf) -> Result<(), String> {
    check_ids_opt(m, true)
}

/// Export trie (`LC_DYLD_EXPORTS_TRIE`, `0x8000_0033`): compressed radix trie mapping exported symbol names to their
/// `__TEXT`-relative image offsets (`R_EXPORT`, `R_EXPORT_DATA`, 5-byte fixed ULEB128). Follows the chained fixups in `__LINKEDIT`.
struct ExportTrie {
    /// Trie bytes padded to 8 bytes (empty when no symbols are exported).
    bytes: Vec<u8>,
    /// The record for each terminal's 5-byte ULEB128 address, relative to `__LINKEDIT`.
    recs: Vec<[u32; 4]>,
}

/// A name that other images can find in this one, and the kind and `x` of the record for its address.
type Export<'a> = (&'a [u8], [u32; 2]);

struct TrieNode<'a> {
    op: Option<[u32; 2]>,
    edges: Vec<(&'a [u8], usize)>,
}

fn build_trie_node<'a>(nodes: &mut Vec<TrieNode<'a>>, items: &[Export<'a>], prefix_len: usize) -> usize {
    let idx = nodes.len();
    nodes.push(TrieNode { op: None, edges: Vec::new() });
    let mut start = 0;
    if items[0].0.len() == prefix_len {
        nodes[idx].op = Some(items[0].1);
        start = 1;
    }
    let mut i = start;
    let mut edges = Vec::new();
    while i < items.len() {
        let b0 = items[i].0[prefix_len];
        let mut j = i + 1;
        while j < items.len() && items[j].0[prefix_len] == b0 {
            j += 1;
        }
        let first = items[i].0;
        let last = items[j - 1].0;
        let mut lcp = prefix_len + 1;
        while lcp < first.len() && lcp < last.len() && first[lcp] == last[lcp] {
            lcp += 1;
        }
        let child = build_trie_node(nodes, &items[i..j], lcp);
        edges.push((&first[prefix_len..lcp], child));
        i = j;
    }
    nodes[idx].edges = edges;
    idx
}

fn uleb_len(mut v: u64) -> usize {
    let mut n = 1;
    while v >= 0x80 {
        v >>= 7;
        n += 1;
    }
    n
}

/// The exports of `m`: the functions that `place` finds in the image (the `x` of their `R_EXPORT` record), the statics.
fn exports(m: &ModuleBuf, place: impl Fn(u32) -> Option<u32>) -> Vec<Export<'_>> {
    use crate::unwind::{R_EXPORT, R_EXPORT_DATA};
    let funcs = m.exports.iter().filter_map(|(name, f)| Some((name.as_bytes(), [R_EXPORT, place(*f)?])));
    let data = m.data_exports.iter().map(|(name, off)| (name.as_bytes(), [R_EXPORT_DATA, *off]));
    let mut v: Vec<Export> = funcs.chain(data).filter(|e| !e.0.is_empty() && !e.0.contains(&0)).collect();
    v.sort_unstable();
    v.dedup_by_key(|x| x.0);
    v
}

/// Where the ops of the exported function `f` start, if the image keeps it.
fn export_op(m: &ModuleBuf, funcs: Option<&Funcs>, f: u32) -> Option<u32> {
    let first = *m.func_first_op.as_slice()[..m.n_funcs].get(f as usize)?;
    let live = match funcs {
        None => true,
        Some(fs) => match fs.of_id.get(f as usize) {
            Some(&r) => r == u32::MAX || fs.live[r as usize],
            None => fs.holder(first).is_none_or(|r| fs.live[r]),
        },
    };
    live.then_some(first)
}

/// Builds the export trie for `items`, placed at byte `at` of `__LINKEDIT`.
fn export_trie(items: Vec<Export>, at: u32) -> ExportTrie {
    if items.is_empty() {
        return ExportTrie { bytes: Vec::new(), recs: Vec::new() };
    }
    let mut nodes = Vec::with_capacity(items.len() * 2);
    build_trie_node(&mut nodes, &items, 0);

    // Fixed-point node offsets (each terminal has fixed 7 bytes: terminalSize=6, flags=0, 5-byte ULEB128 address).
    let mut offs = vec![0usize; nodes.len()];
    loop {
        let mut cur = 0usize;
        let mut changed = false;
        for (k, node) in nodes.iter().enumerate() {
            if offs[k] != cur {
                offs[k] = cur;
                changed = true;
            }
            cur += if node.op.is_some() { 7 } else { 1 };
            cur += 1;
            for &(edge, child) in &node.edges {
                cur += edge.len() + 1 + uleb_len(offs[child] as u64);
            }
        }
        if !changed {
            break;
        }
    }

    let mut bytes = Vec::new();
    let mut recs = Vec::with_capacity(items.len());
    for (k, node) in nodes.iter().enumerate() {
        debug_assert_eq!(bytes.len(), offs[k]);
        if let Some([kind, x]) = node.op {
            bytes.push(6); // terminalSize = 1 (flags) + 5 (fixed-width ULEB128 image offset)
            bytes.push(0); // EXPORT_SYMBOL_FLAGS_KIND_REGULAR
            let addr_pos = bytes.len() as u32;
            bytes.extend_from_slice(&[0; 5]);
            recs.push([at + addr_pos, kind | (5 << 8), x, 0]);
        } else {
            bytes.push(0);
        }
        bytes.push(node.edges.len() as u8);
        for &(edge, child) in &node.edges {
            bytes.extend_from_slice(edge);
            bytes.push(0);
            let mut v = offs[child] as u64;
            loop {
                let b = (v & 0x7F) as u8;
                v >>= 7;
                if v == 0 {
                    bytes.push(b);
                    break;
                }
                bytes.push(b | 0x80);
            }
        }
    }
    let padded = bytes.len().next_multiple_of(8);
    bytes.resize(padded, 0);
    ExportTrie { bytes, recs }
}

/// Planned symbol table (`LC_SYMTAB`): one local `N_SECT` symbol per live named function in code order.
/// Separates size/layout planning from parallel in-place emission directly into `Image::blob`, avoiding an
/// intermediate `~120 MB` `sy.bytes` allocation and two redundant copies on large binaries.
struct SymPlan {
    /// `(func_rank, smallest_func_id)` in ascending code order.
    kept: Vec<(u32, u32)>,
    /// Starting byte offset inside the string table for each chunk of `SYM_CHUNK` symbols.
    chunk_str_bases: Vec<usize>,
    nsyms: u32,
    strsize: u32,
    /// Unpadded byte length of the string table (`2 + sum(name.len() + 1)`).
    strlen: usize,
    /// Total 16-aligned byte length of nlists + string table (`16` when `nsyms == 0`).
    total_bytes: usize,
}

const SYM_CHUNK: usize = 2048;

impl SymPlan {
    fn empty() -> Self {
        SymPlan { kept: Vec::new(), chunk_str_bases: Vec::new(), nsyms: 0, strsize: 0, strlen: 0, total_bytes: 16 }
    }
}

/// Plans the symbol table of the functions `funcs` keeps (100% deterministic code order, smallest id per function).
fn plan_symbols(m: &ModuleBuf, funcs: &Funcs, parallel: bool) -> SymPlan {
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs.min(m.names.len())];
    plan_symbols_raw(&m.names, ffo, funcs, parallel)
}

fn plan_symbols_raw(names: &[Box<str>], ffo: &[u32], funcs: &Funcs, parallel: bool) -> SymPlan {
    let has_of_id = funcs.of_id.len() >= ffo.len();
    let kept: Vec<(u32, u32)> = if has_of_id {
        // O(N) bucket dedup: `id` increases monotonically, so the first hit per `r` is the smallest `id`, and scanning
        // `0..funcs.starts.len()` yields ascending `r` order — bit-identical to `sort_unstable` + `dedup_by_key`.
        let mut first_id = vec![u32::MAX; funcs.starts.len()];
        let mut count = 0usize;
        for (id, (name, &first)) in names.iter().zip(ffo).enumerate() {
            if name.is_empty() {
                continue;
            }
            let r = funcs.of_id[id];
            if r != u32::MAX {
                let ru = r as usize;
                if funcs.starts[ru] == first && funcs.live[ru] && first_id[ru] == u32::MAX {
                    first_id[ru] = id as u32;
                    count += 1;
                }
            }
        }
        let mut kept = Vec::with_capacity(count);
        for (r, &id) in first_id.iter().enumerate() {
            if id != u32::MAX {
                kept.push((r as u32, id));
            }
        }
        kept
    } else {
        let mut kept: Vec<(u32, u32)> = Vec::new();
        for (id, (name, &first)) in names.iter().zip(ffo).enumerate() {
            if name.is_empty() {
                continue;
            }
            if let Ok(r) = funcs.starts.binary_search(&first)
                && funcs.live[r]
            {
                kept.push((r as u32, id as u32));
            }
        }
        kept.sort_unstable();
        kept.dedup_by_key(|x| x.0);
        kept
    };
    let nsyms = kept.len();
    if nsyms == 0 {
        return SymPlan::empty();
    }
    let n_chunks = nsyms.div_ceil(SYM_CHUNK);
    let mut chunk_lens = vec![0usize; n_chunks];
    if parallel && nsyms >= 4096 {
        let lens_base = chunk_lens.as_mut_ptr() as usize;
        par_chunks(concorde_cpu::shared_pool(), n_chunks, 1, &|lo_c, hi_c| {
            for c in lo_c..hi_c {
                let lo = c * SYM_CHUNK;
                let hi = (lo + SYM_CHUNK).min(nsyms);
                let mut sum = 0usize;
                for &(_, id) in &kept[lo..hi] {
                    sum += names[id as usize].len() + 1;
                }
                // SAFETY: chunk index `c` is uniquely owned by this worker.
                unsafe { *(lens_base as *mut usize).add(c) = sum };
            }
        });
    } else {
        for (c, slot) in chunk_lens.iter_mut().enumerate() {
            let lo = c * SYM_CHUNK;
            let hi = (lo + SYM_CHUNK).min(nsyms);
            *slot = kept[lo..hi].iter().map(|&(_, id)| names[id as usize].len() + 1).sum();
        }
    }
    // The string table starts with " \0" (as ld64's), then each name and its NUL.
    let mut chunk_str_bases = Vec::with_capacity(n_chunks);
    let mut strlen = 2usize;
    for len in chunk_lens {
        chunk_str_bases.push(strlen);
        strlen += len;
    }
    let strsize = strlen.next_multiple_of(8);
    let total_bytes = (16 * nsyms + strsize).next_multiple_of(16);
    SymPlan { kept, chunk_str_bases, nsyms: nsyms as u32, strsize: strsize as u32, strlen, total_bytes }
}

/// Writes the planned nlist + string table directly into `dst` and writes the `R_SYM` records into `recs_ptr`
/// (16 bytes per symbol in LE `[u32; 4]` order, optionally remapping op indices), avoiding intermediate Vecs.
#[allow(clippy::too_many_arguments)]
fn write_symbols_impl(
    names: &[Box<str>],
    funcs: &Funcs,
    plan: &SymPlan,
    at: u32,
    dst: &mut [u8],
    recs_base: usize,
    parallel: bool,
    remap: Option<&(dyn Fn(u32, &mut usize) -> u32 + Sync)>,
) {
    let nsyms = plan.kept.len();
    assert!(dst.len() >= plan.total_bytes);
    if nsyms == 0 {
        dst[..plan.total_bytes].fill(0);
        return;
    }
    let sym_bytes = 16 * nsyms;
    dst[sym_bytes] = b' ';
    dst[sym_bytes + 1] = 0;
    if sym_bytes + plan.strlen < plan.total_bytes {
        dst[sym_bytes + plan.strlen..plan.total_bytes].fill(0);
    }
    let hi_vm = ((VM_BASE >> 32) as u32).to_le_bytes();
    let write_chunk = |c: usize, syms_ptr: *mut u8, strs_ptr: *mut u8, recs_ptr: *mut u8, hint: &mut usize| {
        let lo = c * SYM_CHUNK;
        let hi = (lo + SYM_CHUNK).min(nsyms);
        let mut s = plan.chunk_str_bases[c];
        for (i, &(r, id)) in plan.kept[lo..hi].iter().enumerate() {
            let idx = lo + i;
            let name = names[id as usize].as_bytes();
            let op = funcs.starts[r as usize];
            let op = match remap {
                Some(f) => f(op, hint),
                None => op,
            };
            let rec = [at + 16 * idx as u32 + 8, crate::unwind::R_SYM, op, 0u32];
            // SAFETY: chunk `c` owns disjoint ranges `syms[lo*16..hi*16]`, `strs[base..base+len]`, `recs[lo*16..hi*16]`.
            unsafe {
                let nl = syms_ptr.add(idx * 16);
                std::ptr::copy_nonoverlapping((s as u32).to_le_bytes().as_ptr(), nl, 4);
                std::ptr::copy_nonoverlapping([0x0Eu8, 1, 0, 0, 0, 0, 0, 0].as_ptr(), nl.add(4), 8);
                std::ptr::copy_nonoverlapping(hi_vm.as_ptr(), nl.add(12), 4);
                std::ptr::copy_nonoverlapping(name.as_ptr(), strs_ptr.add(s), name.len());
                *strs_ptr.add(s + name.len()) = 0;
                let rp = recs_ptr.add(idx * 16);
                for (k, w) in rec.into_iter().enumerate() {
                    std::ptr::copy_nonoverlapping(w.to_le_bytes().as_ptr(), rp.add(k * 4), 4);
                }
            }
            s += name.len() + 1;
        }
    };
    let n_chunks = plan.chunk_str_bases.len();
    let syms_base = dst.as_mut_ptr() as usize;
    let strs_base = unsafe { dst.as_mut_ptr().add(sym_bytes) } as usize;
    if parallel && nsyms >= 4096 {
        par_chunks(concorde_cpu::shared_pool(), n_chunks, 1, &|lo_c, hi_c| {
            let mut hint = 0usize;
            for c in lo_c..hi_c {
                write_chunk(c, syms_base as *mut u8, strs_base as *mut u8, recs_base as *mut u8, &mut hint);
            }
        });
    } else {
        let mut hint = 0usize;
        for c in 0..n_chunks {
            write_chunk(c, syms_base as *mut u8, strs_base as *mut u8, recs_base as *mut u8, &mut hint);
        }
    }
}

fn write_symbols_raw(
    names: &[Box<str>],
    funcs: &Funcs,
    plan: &SymPlan,
    at: u32,
    dst: &mut [u8],
    parallel: bool,
) -> Vec<[u32; 4]> {
    let mut recs = vec![[0u32; 4]; plan.kept.len()];
    write_symbols_impl(names, funcs, plan, at, dst, recs.as_mut_ptr() as usize, parallel, None);
    recs
}

/// Where the unwind tables went: after the rodata (16-aligned), `__unwind_info` then `__gcc_except_tab`.
#[derive(Clone, Copy, Default)]
struct UnwindSects {
    base: u32,
    info_len: u32,
    lsda_len: u32,
}

/// Optional split code sections inside `__TEXT` (all byte offsets relative to `LF_TEXT_OFF`/`LF_TEXT_VM`):
/// `__text` (`[0 .. hot_bytes)`), optional `__stubs` (`[stub_off .. stub_off + stub_bytes)`),
/// and optional `__text_cold` (`[cold_off .. cold_off + cold_bytes)`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CodeSects {
    pub hot_bytes: u32,
    pub stub_off: u32,
    pub stub_bytes: u32,
    pub cold_off: u32,
    pub cold_bytes: u32,
}

impl CodeSects {
    #[inline]
    pub(crate) const fn has_stubs(self) -> bool {
        self.stub_bytes > 0
    }

    #[inline]
    pub(crate) const fn has_cold(self) -> bool {
        self.cold_bytes > 0
    }

    /// 1-based Mach-O section ordinal of `__TEXT,__text_cold` when `has_cold()` is true.
    #[inline]
    pub(crate) const fn cold_sect_idx(self) -> u8 {
        1 + self.has_stubs() as u8 + 1
    }
}

struct W {
    buf: Vec<u8>,
    base: usize,
    patches: Vec<[u32; 4]>,
}

impl W {
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn be32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }
    fn be64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }
    fn name16(&mut self, s: &str) {
        let mut n = [0u8; 16];
        n[..s.len()].copy_from_slice(s.as_bytes());
        self.buf.extend_from_slice(&n);
    }
    fn patch(&mut self, width: u32, be: bool, field: u8, addend: u32) {
        self.patches.push([(self.base + self.buf.len()) as u32, width | (be as u32) << 8, field as u32, addend]);
        self.buf.resize(self.buf.len() + width as usize, 0);
    }
    fn p32(&mut self, field: u8) {
        self.patch(4, false, field, 0);
    }
    fn p64(&mut self, field: u8) {
        self.patch(8, false, field, 0);
    }
    fn cstr_padded(&mut self, s: &str, total: usize) {
        self.buf.extend_from_slice(s.as_bytes());
        self.buf.resize(self.buf.len() + total - s.len(), 0);
    }
    fn pad_to(&mut self, align: usize) {
        while !self.buf.len().is_multiple_of(align) {
            self.buf.push(0);
        }
    }
}

const VM_BASE: u64 = 0x1_0000_0000;
const LC_SEGMENT_64: u32 = 0x19;

#[derive(Clone, Copy)]
enum V {
    Fixed(u64),
    Field(u8),
}

#[allow(clippy::too_many_arguments)]
fn segment(w: &mut W, name: &str, nsects: u32, flags: u32, prot: u32, vm: [V; 4]) {
    w.u32(LC_SEGMENT_64);
    w.u32(72 + 80 * nsects);
    w.name16(name);
    for v in vm {
        match v {
            V::Fixed(x) => w.u64(x),
            V::Field(f) => w.p64(f),
        }
    }
    w.u32(prot);
    w.u32(prot);
    w.u32(nsects);
    w.u32(flags);
}

/// A section header; `addr` and `off` are layout fields plus addends (`off` `None` for zerofill).
#[allow(clippy::too_many_arguments)]
fn section(
    w: &mut W,
    sect: &str,
    seg: &str,
    addr: (u8, u32),
    size: Result<u64, u8>,
    off: Option<(u8, u32)>,
    align: u32,
    flags: u32,
) {
    w.name16(sect);
    w.name16(seg);
    w.patch(8, false, addr.0, addr.1);
    match size {
        Ok(s) => w.u64(s),
        Err(f) => w.p64(f),
    }
    match off {
        Some((f, a)) => w.patch(4, false, f, a),
        None => w.u32(0),
    }
    w.u32(align);
    w.u32(0);
    w.u32(0);
    w.u32(flags);
    w.u32(0);
    w.u32(0);
    w.u32(0);
}

/// 16 KiB pages of the GOT (one at least, so that the layout of small programs does not change).
fn got_pages(m: &ModuleBuf) -> u32 {
    ((8 * m.imports.len() as u32).div_ceil(PAGE)).max(1)
}

/// GOT entries per page: chains of binds end at page boundaries.
const GOT_PER_PAGE: u64 = PAGE as u64 / 8;

#[allow(clippy::too_many_arguments)]
fn header(
    m: &ModuleBuf,
    w: &mut W,
    fixups_len: u32,
    exports_len: u32,
    d: &DataPlan,
    u: Option<UnwindSects>,
    code_sects: Option<CodeSects>,
    nsyms: u32,
    strsize: u32,
) {
    let ro = !m.rodata.is_empty();
    let n_extra_code = code_sects.map_or(0, |cs| cs.has_stubs() as u32 + cs.has_cold() as u32);
    // `__unwind_info`, and `__gcc_except_tab` when some function has an LSDA.
    let n_usect = u.map_or(0, |u| 1 + (u.lsda_len > 0) as u32);
    let n_dsect =
        (!m.data.is_empty()) as u32 + (d.tvars_size > 0) as u32 + (d.tdata_size > 0) as u32 + (d.tbss_size > 0) as u32;
    let got = (8 * m.imports.len()) as u64;
    let has_exports = (exports_len > 0) as u32;
    let ncmds = 14u32 + m.dylibs.len() as u32 + has_exports;
    let dylib_len = 56u32;
    // `LC_LOAD_DYLIB` of each further library: the command, then its install name padded to 8 bytes.
    let extra_len = |p: &String| 24 + (p.len() as u32 + 1).next_multiple_of(8);
    let extra: u32 = m.dylibs.iter().map(extra_len).sum();
    let nsect = 1 + n_extra_code + ro as u32 + n_usect + (got > 0) as u32 + n_dsect;
    let size_cmds = 72 * 5 + 80 * nsect + 16 + 16 * has_exports + 24 + 80 + 32 + 24 + 24 + 24 + dylib_len + extra + 16;
    w.u32(0xFEED_FACF);
    w.u32(0x0100_000C);
    w.u32(0);
    w.u32(2);
    w.u32(ncmds);
    w.u32(size_cmds);
    w.u32(0x0000_0001 | 0x0000_0004 | 0x0000_0080 | 0x0020_0000 | if d.tvars_size > 0 { 0x0080_0000 } else { 0 });
    w.u32(0);
    let lc_start = w.buf.len();
    segment(w, "__PAGEZERO", 0, 0, 0, [V::Fixed(0), V::Fixed(VM_BASE), V::Fixed(0), V::Fixed(0)]);
    let ntext = 1 + n_extra_code + ro as u32 + n_usect;
    segment(w, "__TEXT", ntext, 0, 5, [V::Fixed(VM_BASE), V::Field(LF_TS), V::Fixed(0), V::Field(LF_TS)]);
    if let Some(cs) = code_sects {
        section(w, "__text", "__TEXT", (LF_TEXT_VM, 0), Ok(cs.hot_bytes as u64), Some((LF_TEXT_OFF, 0)), 4, 0x8000_0400);
        if cs.has_stubs() {
            section(
                w,
                "__stubs",
                "__TEXT",
                (LF_TEXT_VM, cs.stub_off),
                Ok(cs.stub_bytes as u64),
                Some((LF_TEXT_OFF, cs.stub_off)),
                2,
                0x8000_0400,
            );
        }
        if cs.has_cold() {
            section(
                w,
                "__text_cold",
                "__TEXT",
                (LF_TEXT_VM, cs.cold_off),
                Ok(cs.cold_bytes as u64),
                Some((LF_TEXT_OFF, cs.cold_off)),
                4,
                0x8000_0400,
            );
        }
    } else {
        section(w, "__text", "__TEXT", (LF_TEXT_VM, 0), Err(LF_TEXT_SECT_SIZE), Some((LF_TEXT_OFF, 0)), 2, 0x8000_0400);
    }
    if ro {
        section(w, "__const", "__TEXT", (LF_RODATA_VM, 0), Ok(m.rodata.len() as u64), Some((LF_RO_OFF, 0)), 4, 0);
    }
    if let Some(u) = u {
        let (b, n) = (u.base, u.info_len);
        section(w, "__unwind_info", "__TEXT", (LF_RODATA_VM, b), Ok(n as u64), Some((LF_RO_OFF, b)), 2, 0);
        if u.lsda_len > 0 {
            let (lb, ln) = (b + n, u.lsda_len as u64);
            section(w, "__gcc_except_tab", "__TEXT", (LF_RODATA_VM, lb), Ok(ln), Some((LF_RO_OFF, lb)), 2, 0);
        }
    }
    segment(
        w,
        "__DATA_CONST",
        (got > 0) as u32,
        0x10,
        3,
        [
            V::Field(LF_GOT_VM),
            V::Fixed((got_pages(m) * PAGE) as u64),
            V::Field(LF_GOT_OFF),
            V::Fixed((got_pages(m) * PAGE) as u64),
        ],
    );
    if got > 0 {
        section(w, "__got", "__DATA_CONST", (LF_GOT_VM, 0), Ok(got), Some((LF_GOT_OFF, 0)), 3, 6);
    }
    segment(
        w,
        "__DATA",
        n_dsect,
        0,
        3,
        [V::Field(LF_DATA_VM), V::Field(LF_DS), V::Field(LF_DATA_OFF), V::Field(LF_DS)],
    );
    let dsec = |w: &mut W, name: &str, off: u32, size: u32, flags: u32, zerofill: bool| {
        let o = if zerofill { None } else { Some((LF_DATA_OFF, off)) };
        section(w, name, "__DATA", (LF_DATA_VM, off), Ok(size as u64), o, 4, flags);
    };
    if !m.data.is_empty() {
        dsec(w, "__data", 0, m.data.len() as u32, 0, false);
    }
    if d.tvars_size > 0 {
        dsec(w, "__thread_vars", d.tvars_off, d.tvars_size, 0x13, false);
    }
    if d.tdata_size > 0 {
        dsec(w, "__thread_data", d.tdata_off, d.tdata_size, 0x11, false);
    }
    if d.tbss_size > 0 {
        dsec(w, "__thread_bss", d.tbss_off, d.tbss_size, 0x12, true);
    }
    segment(
        w,
        "__LINKEDIT",
        0,
        0,
        1,
        [V::Field(LF_LE_VM), V::Field(LF_LE_VMSIZE), V::Field(LF_LE_OFF), V::Field(LF_LE_SIZE)],
    );
    w.u32(0x8000_0034); // LC_DYLD_CHAINED_FIXUPS
    w.u32(16);
    w.p32(LF_LE_OFF);
    w.u32(fixups_len);
    if exports_len > 0 {
        w.u32(0x8000_0033); // LC_DYLD_EXPORTS_TRIE
        w.u32(16);
        w.patch(4, false, LF_LE_OFF, fixups_len);
        w.u32(exports_len);
    }
    // The symbols follow the fixups (and export trie, if any), their strings the symbols; without symbols an empty
    // string table of 16 bytes.
    let sym_off = fixups_len + exports_len;
    w.u32(2); // LC_SYMTAB
    w.u32(24);
    w.patch(4, false, LF_LE_OFF, sym_off);
    w.u32(nsyms);
    w.patch(4, false, LF_LE_OFF, sym_off + 16 * nsyms);
    w.u32(if nsyms == 0 { 16 } else { strsize });
    w.u32(0xB); // LC_DYSYMTAB: every symbol is local
    w.u32(80);
    for v in [0, nsyms, nsyms, 0, nsyms, 0] {
        w.u32(v);
    }
    w.buf.resize(w.buf.len() + 48, 0);
    w.u32(0xE); // LC_LOAD_DYLINKER
    w.u32(32);
    w.u32(12);
    w.cstr_padded("/usr/lib/dyld", 20);
    w.u32(0x1B); // LC_UUID
    w.u32(24);
    w.buf.extend_from_slice(b"ConcordeCodegen0");
    w.u32(0x32); // LC_BUILD_VERSION
    w.u32(24);
    w.u32(1);
    w.u32(14 << 16);
    w.u32(14 << 16);
    w.u32(0);
    w.u32(0x8000_0028); // LC_MAIN
    w.u32(24);
    w.p64(LF_ENTRY_OFF);
    w.u64(0);
    w.u32(0xC); // LC_LOAD_DYLIB
    w.u32(dylib_len);
    w.u32(24);
    w.u32(2);
    w.u32(1356 << 16);
    w.u32(1 << 16);
    w.cstr_padded("/usr/lib/libSystem.B.dylib", (dylib_len - 24) as usize);
    for p in &m.dylibs {
        let len = extra_len(p);
        w.u32(0xC); // LC_LOAD_DYLIB
        w.u32(len);
        w.u32(24);
        w.u32(2);
        w.u32(1 << 16);
        w.u32(1 << 16);
        w.cstr_padded(p, (len - 24) as usize);
    }
    w.u32(0x1D); // LC_CODE_SIGNATURE
    w.u32(16);
    w.p32(LF_SIG_OFF);
    w.p32(LF_SIG_SIZE);
    assert_eq!(w.buf.len() - lc_start, size_cmds as usize);
}

/// Chained fixups blob: `__DATA_CONST` holds the GOT (one bind per import, binding its entry of the deduplicated
/// import table `it`); `__DATA` holds the chains over the data image (rebases, TLV thunk binds).
fn fixups(m: &ModuleBuf, d: &DataPlan, it: &ImportTable, w: &mut W) {
    let n = m.imports.len() as u32;
    let n_names = it.names.len() as u32;
    let mut syms = Vec::new();
    let mut offs = Vec::new();
    for s in &it.names {
        offs.push(syms.len() as u32);
        syms.extend_from_slice(s.as_bytes());
        syms.push(0);
    }
    let starts = 32u32;
    let got_starts = 24u32; // offset of each starts_in_segment from `starts`
    let pages = got_pages(m);
    let got_len = if n > 0 { (22 + 2 * pages + 7) & !7 } else { 0 };
    let data_starts = got_starts + got_len;
    let data_len = if d.n_fixups > 0 { (22 + 2 * d.page_start.len() as u32 + 7) & !7 } else { 0 };
    let imports = starts + data_starts + data_len;
    let symbols = imports + 4 * n_names;
    w.u32(0); // fixups_version
    w.u32(starts);
    w.u32(imports);
    w.u32(symbols);
    w.u32(n_names);
    w.u32(1); // DYLD_CHAINED_IMPORT
    w.u32(0); // uncompressed symbols
    w.u32(0); // pad to 32
    w.u32(5); // seg_count
    for i in 0..5u32 {
        w.u32(match i {
            2 if n > 0 => got_starts,
            3 if d.n_fixups > 0 => data_starts,
            _ => 0,
        });
    }
    if n > 0 {
        // dyld_chained_starts_in_segment for __DATA_CONST: one chain per page, each starting at the page's start.
        w.u32(got_len);
        w.u16(PAGE as u16);
        w.u16(2); // DYLD_CHAINED_PTR_64
        w.patch(8, false, LF_GOT_OFF, 0);
        w.u32(0);
        w.u16(pages as u16);
        for _ in 0..pages {
            w.u16(0);
        }
        w.pad_to(8);
    }
    if d.n_fixups > 0 {
        w.u32(data_len);
        w.u16(PAGE as u16);
        w.u16(2);
        w.patch(8, false, LF_DATA_OFF, 0);
        w.u32(0);
        w.u16(d.page_start.len() as u16);
        for &p in &d.page_start {
            w.u16(p);
        }
        w.pad_to(8);
    }
    assert_eq!(w.buf.len() as u32, imports);
    for (&o, s) in offs.iter().zip(&it.names) {
        // Lib ordinal (1: libSystem; 2..: `ModuleBuf::dylibs`; 0xFE: flat lookup for weak imports not in `import_lib`),
        // bit 8: `weak_import` (`dyld` binds missing symbols to `NULL`), bits 9..31: name offset.
        let is_weak = m.weak_imports.binary_search_by(|w| w.as_str().cmp(*s)).is_ok();
        let lib = match m.import_lib.get(*s).copied() {
            Some(ord) => ord as u32,
            None if is_weak => 0xFE, // BIND_SPECIAL_DYLIB_FLAT_LOOKUP (-2i8 as u8)
            None => 1,
        };
        w.u32(lib | (u32::from(is_weak) << 8) | (o << 9));
    }
    w.buf.extend_from_slice(&syms);
    w.pad_to(8);
}

fn codedir(ident: &str, hash_off: u32, w: &mut W) {
    w.be32(0xFADE_0CC0);
    w.patch(4, true, LF_SB_LEN, 0);
    w.be32(1);
    w.be32(0);
    w.be32(20);
    w.be32(0xFADE_0C02);
    w.patch(4, true, LF_CD_LEN, 0);
    w.be32(0x0002_0400);
    w.be32(0x0002_0002);
    w.be32(hash_off);
    w.be32(88);
    w.be32(0);
    w.patch(4, true, LF_NSLOTS, 0);
    w.patch(4, true, LF_SIG_OFF, 0);
    w.buf.extend_from_slice(&[32, 2, 0, 12]);
    w.be32(0);
    w.be32(0);
    w.be32(0);
    w.be32(0);
    w.be64(0);
    w.be64(0);
    w.patch(8, true, LF_TS, 0);
    w.be64(1);
    w.cstr_padded(ident, (hash_off - 88) as usize);
}

/// What of the image's layout comes before `__LINKEDIT` (`link::layout`'s inputs but the symbol table's and the code
/// signature's sizes): where the code, rodata, GOT and data go is known from it and the code's size, so the code can be
/// emitted before the symbol table is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub text_off: u32,
    pub ro_pad: u32,
    pub data_pad: u32,
    pub got_size: u32,
    pub tvars_rel: u32,
}

impl Image {
    /// The image's `Shape`.
    pub fn shape(&self) -> Shape {
        Shape {
            text_off: self.text_off,
            ro_pad: self.ro_pad,
            data_pad: self.data_pad,
            got_size: self.got_size,
            tvars_rel: self.tvars_rel,
        }
    }
}

/// Planned Mach-O static image before materializing its byte blob. Allows the GPU back end to write the blob and
/// metadata tables directly into its reusable unified-memory upload buffer in one pass (eliminating intermediate
/// `DataPlan::bytes` and `Image::blob` allocations and copies) while sharing the exact same layout with `CpuBackend`.
pub(crate) struct ImagePlan {
    wh_buf: Vec<u8>,
    wf_buf: Vec<u8>,
    wc_buf: Vec<u8>,
    ex: ExportTrie,
    got_ordinals: Vec<u32>,
    data_plan: DataPlan,
    uplan: Option<crate::unwind::Plan>,
    sym_plan: SymPlan,
    all_funcs: Option<Funcs>,
    le_start: usize,
    cd_start: usize,
    got_start: usize,
    ro_start: usize,
    ubase: u32,
    data_start: usize,
    total_blob: usize,
    pub regions: Vec<[u32; 4]>,
    pub patches: Vec<[u32; 4]>,
    pub text_off: u32,
    pub ro_pad: u32,
    pub data_pad: u32,
    pub fixups_len: u32,
    pub exports_len: u32,
    pub le_len: u32,
    pub hash_off: u32,
    pub got_size: u32,
    pub tvars_rel: u32,
    pub error: Option<String>,
}

impl ImagePlan {
    pub fn n_relocs(&self) -> usize {
        self.data_plan.relocs.len()
    }

    pub fn n_unwind_recs(&self) -> usize {
        self.uplan.as_ref().map_or(0, |u| u.recs.len()) + self.ex.recs.len() + self.sym_plan.nsyms as usize
    }

    pub fn packed_size(&self) -> usize {
        self.total_blob.next_multiple_of(16)
            + (self.regions.len() + self.patches.len() + self.n_relocs() + self.n_unwind_recs()) * 16
            + 16
    }

    /// Writes every blob region except the symbol table directly into `dst[..self.total_blob]`.
    fn write_non_sym_regions(&self, m: &ModuleBuf, dst: &mut [u8]) {
        let hdr_len = self.wh_buf.len();
        dst[..hdr_len].copy_from_slice(&self.wh_buf);
        dst[self.le_start..self.le_start + self.fixups_len as usize].copy_from_slice(&self.wf_buf);
        if !self.ex.bytes.is_empty() {
            let ex_off = self.le_start + self.fixups_len as usize;
            dst[ex_off..ex_off + self.exports_len as usize].copy_from_slice(&self.ex.bytes);
        }
        dst[self.cd_start..self.cd_start + self.wc_buf.len()].copy_from_slice(&self.wc_buf);
        if !self.got_ordinals.is_empty() {
            let n = self.got_ordinals.len() as u64;
            for i in 0..n {
                let next = if i + 1 < n && (i + 1) % GOT_PER_PAGE != 0 { 2u64 } else { 0 };
                let off = self.got_start + (i as usize) * 8;
                dst[off..off + 8]
                    .copy_from_slice(&(self.got_ordinals[i as usize] as u64 | next << 51 | 1u64 << 63).to_le_bytes());
            }
        }
        if let Some(u) = &self.uplan {
            par_copy_bytes(&mut dst[self.ro_start..self.ro_start + m.rodata.len()], &m.rodata);
            let u_off = self.ro_start + self.ubase as usize;
            if self.ro_start + m.rodata.len() < u_off {
                dst[self.ro_start + m.rodata.len()..u_off].fill(0);
            }
            par_copy_bytes(&mut dst[u_off..u_off + u.bytes.len()], &u.bytes);
            let ro_end = self.ro_start + self.ro_pad as usize;
            if u_off + u.bytes.len() < ro_end {
                dst[u_off + u.bytes.len()..ro_end].fill(0);
            }
        } else if self.ro_pad > 0 {
            par_copy_bytes(&mut dst[self.ro_start..self.ro_start + m.rodata.len()], &m.rodata);
            let ro_end = self.ro_start + self.ro_pad as usize;
            if self.ro_start + m.rodata.len() < ro_end {
                dst[self.ro_start + m.rodata.len()..ro_end].fill(0);
            }
        }
        if self.data_pad > 0 {
            self.data_plan.write_into(m, &mut dst[self.data_start..self.data_start + self.data_pad as usize]);
        }
    }

    /// Materializes an owned [`Image`] for `CpuBackend`.
    pub fn into_image(self, m: &ModuleBuf, funcs: Option<&Funcs>) -> Image {
        let mut blob = vec![0u8; self.total_blob];
        self.write_non_sym_regions(m, &mut blob);
        let sym_off = self.le_start + (self.fixups_len + self.exports_len) as usize;
        let fs = funcs.or(self.all_funcs.as_ref());
        let sym_recs = match fs {
            Some(f) if self.sym_plan.nsyms > 0 => write_symbols_raw(
                &m.names,
                f,
                &self.sym_plan,
                self.fixups_len + self.exports_len,
                &mut blob[sym_off..sym_off + self.sym_plan.total_bytes],
                true,
            ),
            _ => Vec::new(),
        };
        let mut unwind_recs = self.uplan.map_or_else(Vec::new, |u| u.recs);
        unwind_recs.reserve(self.ex.recs.len() + sym_recs.len());
        unwind_recs.extend_from_slice(&self.ex.recs);
        unwind_recs.extend_from_slice(&sym_recs);
        Image {
            blob,
            regions: self.regions,
            patches: self.patches,
            text_off: self.text_off,
            ro_pad: self.ro_pad,
            data_pad: self.data_pad,
            fixups_len: self.fixups_len,
            le_len: self.le_len,
            hash_off: self.hash_off,
            got_size: self.got_size,
            relocs: self.data_plan.relocs,
            tvars_rel: self.tvars_rel,
            unwind_recs,
            error: self.error,
        }
    }

    /// Writes `blob | regions | patches | relocs | unwind_recs` (each 16-aligned) directly into `dst` (the GPU
    /// back end's reusable unified-memory upload buffer), avoiding intermediate `blob` and `sym_recs` allocations.
    /// Returns `(blob_len, regions_off, patches_off, relocs_off, unwind_off)`.
    pub fn pack_into(
        &self,
        m: &ModuleBuf,
        funcs: Option<&Funcs>,
        dst: &mut [u8],
        remap: Option<&(dyn Fn(u32, &mut usize) -> u32 + Sync)>,
    ) -> (usize, usize, usize, usize, usize) {
        let blob_aligned = self.total_blob.next_multiple_of(16);
        let regions_off = blob_aligned;
        let patches_off = regions_off + self.regions.len() * 16;
        let relocs_off = patches_off + self.patches.len() * 16;
        let unwind_off = relocs_off + self.data_plan.relocs.len() * 16;
        let n_uplan = self.uplan.as_ref().map_or(0, |u| u.recs.len());
        let n_ex = self.ex.recs.len();
        let n_sym = self.sym_plan.nsyms as usize;
        let end_pos = unwind_off + (n_uplan + n_ex + n_sym) * 16;
        assert!(dst.len() >= end_pos + 16);

        self.write_non_sym_regions(m, &mut dst[..self.total_blob]);
        if self.total_blob < blob_aligned {
            dst[self.total_blob..blob_aligned].fill(0);
        }

        let sym_off = self.le_start + (self.fixups_len + self.exports_len) as usize;
        let sym_recs_off = unwind_off + (n_uplan + n_ex) * 16;
        let fs = funcs.or(self.all_funcs.as_ref());
        match fs {
            Some(f) if n_sym > 0 => {
                let (blob_part, tail_part) = dst.split_at_mut(sym_recs_off);
                assert!(tail_part.len() >= n_sym * 16);
                write_symbols_impl(
                    &m.names,
                    f,
                    &self.sym_plan,
                    self.fixups_len + self.exports_len,
                    &mut blob_part[sym_off..sym_off + self.sym_plan.total_bytes],
                    tail_part.as_mut_ptr() as usize,
                    true,
                    remap,
                );
            }
            _ => dst[sym_off..sym_off + self.sym_plan.total_bytes].fill(0),
        }

        #[inline]
        unsafe fn put_rec(p: *mut u8, r: [u32; 4]) {
            for (k, w) in r.into_iter().enumerate() {
                let bytes = w.to_le_bytes();
                // SAFETY: caller guarantees `p..p+16` is valid and uniquely owned.
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p.add(k * 4), 4) };
            }
        }

        let dst_base = dst.as_mut_ptr() as usize;
        let write_recs = |recs: &[[u32; 4]], base_off: usize, do_remap: bool| {
            if recs.is_empty() {
                return;
            }
            #[cfg(target_endian = "little")]
            if !do_remap || remap.is_none() {
                let nbytes = recs.len() * 16;
                // SAFETY: `[u32; 4]` has no padding and native little-endian bytes match wire LE layout.
                let src = unsafe { std::slice::from_raw_parts(recs.as_ptr() as *const u8, nbytes) };
                // SAFETY: `dst[base_off..base_off + nbytes]` is uniquely owned inside `dst`.
                let out = unsafe { std::slice::from_raw_parts_mut((dst_base as *mut u8).add(base_off), nbytes) };
                par_copy_bytes(out, src);
                return;
            }
            let chunk = if recs.len() >= 16_384 { 4096 } else { recs.len().max(1) };
            par_chunks(concorde_cpu::shared_pool(), recs.len(), chunk, &|lo, hi| {
                let out = dst_base as *mut u8;
                let mut hint = 0usize;
                for (j, &(mut r)) in recs[lo..hi].iter().enumerate() {
                    // (`x` of `R_EXPORT_DATA` is an offset in the data, not an op.)
                    if do_remap
                        && (r[1] & 0xFF) != crate::unwind::R_EXPORT_DATA
                        && let Some(map) = remap
                    {
                        r[2] = map(r[2], &mut hint);
                        if (r[1] & 0xFF) == crate::unwind::R_DIFF {
                            r[3] = map(r[3], &mut hint);
                        }
                    }
                    // SAFETY: disjoint 16-byte slots within `dst`.
                    unsafe { put_rec(out.add(base_off + (lo + j) * 16), r) };
                }
            });
        };
        write_recs(&self.regions, regions_off, false);
        write_recs(&self.patches, patches_off, false);
        write_recs(&self.data_plan.relocs, relocs_off, false);
        if let Some(u) = &self.uplan {
            write_recs(&u.recs, unwind_off, true);
        }
        if !self.ex.recs.is_empty() {
            write_recs(&self.ex.recs, unwind_off + n_uplan * 16, true);
        }

        dst[end_pos..end_pos + 16].fill(0);
        (self.total_blob, regions_off, patches_off, relocs_off, unwind_off)
    }
}

pub(crate) fn plan_image_with_far(
    m: &ModuleBuf,
    ident: &str,
    funcs: Option<&Funcs>,
    may_be_far: bool,
    shape: &mut dyn FnMut(Shape, u64),
) -> ImagePlan {
    plan_image_with_far_inner(m, ident, funcs, may_be_far, m.n_funcs >= 4096, shape)
}

fn plan_image_with_far_inner(
    m: &ModuleBuf,
    ident: &str,
    funcs: Option<&Funcs>,
    may_be_far: bool,
    overlap_unwind: bool,
    shape: &mut dyn FnMut(Shape, u64),
) -> ImagePlan {
    assert!(ident.len() < IDENT_MAX);
    let mut regions = Vec::with_capacity(6);
    let mut patches = Vec::new();
    // Every function when the caller did not say which the image keeps (only looked for when needed).
    let all = (funcs.is_none() && (m.personality.is_some() || !m.names.is_empty())).then(|| Funcs::all(m));
    let fs = funcs.or(all.as_ref());
    // The unwind tables follow the rodata in its region (`LF_RO_OFF`), so the layout does not change shape.
    let ubase = (m.rodata.len() as u32 + 15) & !15;
    let plan_linkedit = |m: &ModuleBuf, fs: Option<&Funcs>, par_syms: bool| {
        let mut wf = W { buf: Vec::new(), base: 0, patches: Vec::new() };
        let sp = concorde_cpu::trace::span("image: imports, plan data");
        let it = import_table(m);
        let plan = plan_data(m, &it, fs);
        fixups(m, &plan, &it, &mut wf);
        drop(sp);
        let fixups_len = wf.buf.len() as u32;
        let ex = export_trie(exports(m, |f| export_op(m, fs, f)), fixups_len);
        let exports_len = ex.bytes.len() as u32;
        let sp = concorde_cpu::trace::span("image: symbols");
        let sym_plan = match fs {
            Some(f) if !m.names.is_empty() => plan_symbols(m, f, par_syms),
            _ => SymPlan::empty(),
        };
        drop(sp);
        (it.ordinal, plan, wf, fixups_len, ex, exports_len, sym_plan)
    };
    // Overlap unwind planning (`unwind::plan_with_far`, which uses `shared_pool`) with imports/data/fixups/exports/
    // symbols planning on large modules; pass `par_syms = false` while overlapped so `unwind` gets uncontended pool use.
    let ((got_ordinals, plan, mut wf, fixups_len, ex, exports_len, sym_plan), uplan) =
        if overlap_unwind && let Some(((_, at), f)) = m.personality.zip(fs) {
            #[derive(Clone, Copy)]
            struct ModRef<'a>(&'a ModuleBuf);
            // SAFETY: both tasks only read immutable CPU-side slices of `m` while no GPU batch accesses `m`.
            unsafe impl Send for ModRef<'_> {}
            unsafe impl Sync for ModRef<'_> {}
            let mr = ModRef(m);
            std::thread::scope(|s| {
                let h = s.spawn(move || {
                    let mr = mr;
                    let _sp = concorde_cpu::trace::span("image: unwind plan");
                    crate::unwind::plan_with_far(mr.0, ubase, at, f, may_be_far)
                });
                let le = plan_linkedit(m, fs, false);
                (le, Some(h.join().expect("macho unwind plan panicked")))
            })
        } else {
            let le = plan_linkedit(m, fs, true);
            let sp = concorde_cpu::trace::span("image: unwind plan");
            let uplan =
                m.personality.zip(fs).map(|((_, at), f)| crate::unwind::plan_with_far(m, ubase, at, f, may_be_far));
            drop(sp);
            (le, uplan)
        };
    let error = uplan.as_ref().and_then(|p| p.bad_pad).map(|i| {
        format!(
            "codegen error at op {i} ({:?}): its landing pad names a block that does not exist",
            m.ops()[i as usize]
        )
    });
    let usects = uplan.as_ref().map(|p| UnwindSects {
        base: ubase,
        info_len: p.info_len,
        lsda_len: p.bytes.len() as u32 - p.info_len,
    });
    let le_len = fixups_len + exports_len + sym_plan.total_bytes as u32;
    let hash_off = (88 + ident.len() as u32 + 1 + 3) & !3;
    let mut wh = W { buf: Vec::new(), base: 0, patches: Vec::new() };
    header(m, &mut wh, fixups_len, exports_len, &plan, usects, None, sym_plan.nsyms, sym_plan.strsize);
    let text_off = ((wh.buf.len() as u32) + 15) & !15;
    let ro_pad = match &uplan {
        Some(u) => (ubase + u.bytes.len() as u32 + 15) & !15,
        None => ubase,
    };
    let got_size = got_pages(m) * PAGE;
    shape(Shape { text_off, ro_pad, data_pad: plan.total, got_size, tvars_rel: plan.tvars_off }, le_len as u64);
    wh.pad_to(4);

    // Pre-compute every region's exact offset so callers can materialize straight into their destination buffer.
    let hdr_len = wh.buf.len();
    let le_start = hdr_len;
    let cd_start = le_start + le_len as usize;
    let mut wc = W { buf: Vec::new(), base: cd_start, patches: Vec::new() };
    codedir(ident, hash_off, &mut wc);
    let got_start = cd_start + wc.buf.len();
    let got_len = m.imports.len() * 8;
    let ro_start = got_start + got_len;
    let has_ro = uplan.is_some() || ro_pad > 0;
    let ro_region_len = if has_ro { ro_pad as usize } else { 0 };
    let data_start = ro_start + ro_region_len;
    let data_pad = plan.total;
    let total_blob = data_start + data_pad as usize;

    patches.append(&mut wh.patches);
    regions.push([0, hdr_len as u32, LF_ZERO as u32, 0]);

    for p in &mut wf.patches {
        p[0] += le_start as u32;
    }
    patches.append(&mut wf.patches);
    regions.push([le_start as u32, le_len, LF_LE_OFF as u32, 0]);

    patches.append(&mut wc.patches);
    regions.push([cd_start as u32, wc.buf.len() as u32, LF_SIG_OFF as u32, 0]);

    if !m.imports.is_empty() {
        regions.push([got_start as u32, got_len as u32, LF_GOT_OFF as u32, 0]);
    }
    if let Some(u) = &uplan {
        let at = (ro_start + ubase as usize) as u32;
        patches.extend(u.patches.iter().map(|p| [p[0] + at, p[1], p[2], p[3]]));
        regions.push([ro_start as u32, ro_pad, LF_RO_OFF as u32, 0]);
    } else if ro_pad > 0 {
        regions.push([ro_start as u32, ro_pad, LF_RO_OFF as u32, 0]);
    }
    if data_pad > 0 {
        regions.push([data_start as u32, data_pad, LF_DATA_OFF as u32, 0]);
    }
    let tvars_rel = plan.tvars_off;
    ImagePlan {
        wh_buf: wh.buf,
        wf_buf: wf.buf,
        wc_buf: wc.buf,
        ex,
        got_ordinals,
        data_plan: plan,
        uplan,
        sym_plan,
        all_funcs: all,
        le_start,
        cd_start,
        got_start,
        ro_start,
        ubase,
        data_start,
        total_blob,
        regions,
        patches,
        text_off,
        ro_pad,
        data_pad,
        fixups_len,
        exports_len,
        le_len,
        hash_off,
        got_size,
        tvars_rel,
        error,
    }
}

pub(crate) fn build_image_with_far(
    m: &ModuleBuf,
    ident: &str,
    funcs: Option<&Funcs>,
    may_be_far: bool,
    shape: &mut dyn FnMut(Shape, u64),
) -> Image {
    plan_image_with_far(m, ident, funcs, may_be_far, shape).into_image(m, funcs)
}

/// Builds a Mach-O static image template for the native/reordered ARM64 linker (`native.rs`), using prebuilt
/// `uplan` (sorted in exact `layout.order` address order) and direct word-offset `R_SYM`/`R_EXPORT` records.
/// Unwind-independent Mach-O data/fixups/exports/symbols pre-plan that runs in parallel with `build_native_unwind`.
pub(crate) struct NativePrePlan {
    it_ordinal: Vec<u32>,
    plan: DataPlan,
    wf: W,
    ex: ExportTrie,
    sym_items: Vec<(u32, u32)>,
    nsyms: u32,
    strsize: u32,
    sym_total_bytes: usize,
}

/// Zero-blob native Mach-O image plan: writes header, `__const`, `__unwind_info`, `__DATA`, `__got`, `__LINKEDIT`
/// (fixups, exports, symbol table), and `CodeDirectory` directly into the final output buffer without allocating or
/// copying an intermediate `Image::blob`.
pub(crate) struct NativeImagePlan {
    pre: NativePrePlan,
    uplan: Option<crate::unwind::Plan>,
    code_sects: Option<CodeSects>,
    wh: W,
    wc: W,
    ubase: u32,
    text_off: u32,
    ro_pad: u32,
    data_pad: u32,
    fixups_len: u32,
    le_len: u32,
    hash_off: u32,
    got_size: u32,
}

/// Builds the unwind-independent parts of a native Mach-O image (import table, `__DATA` plan, chained fixups, export
/// trie, and sorted live symbol list). Safe to run in parallel with `build_native_unwind`.
pub(crate) fn prepare_native_pre_plan(
    m: &ModuleBuf,
    funcs: Option<&Funcs>,
    live_ids: &[bool],
    fn_word_off: &[u32],
) -> NativePrePlan {
    let mut wf = W { buf: Vec::new(), base: 0, patches: Vec::new() };
    let it = import_table(m);
    let plan = plan_data(m, &it, funcs);
    fixups(m, &plan, &it, &mut wf);
    let fixups_len = wf.buf.len() as u32;
    let it_ordinal = it.ordinal;

    let kept_at = |f: u32| {
        let live = live_ids.get(f as usize).copied().unwrap_or(false);
        fn_word_off.get(f as usize).copied().filter(|&o| live && o != u32::MAX)
    };
    let ex = export_trie(exports(m, kept_at), fixups_len);

    // Symbol table (`LC_SYMTAB`) using direct `fn_word_off[fid]` in `R_SYM` records, ordered by ascending word offset.
    let mut sym_items: Vec<(u32, u32)> = Vec::with_capacity(m.names.len().min(m.n_funcs));
    for (fid, name) in m.names.iter().enumerate().take(m.n_funcs) {
        if !name.is_empty()
            && live_ids.get(fid).copied().unwrap_or(false)
            && let Some(&w) = fn_word_off.get(fid).filter(|&&o| o != u32::MAX)
        {
            sym_items.push((w, fid as u32));
        }
    }
    sym_items.sort_unstable();
    sym_items.dedup_by_key(|x| x.0);
    let nsyms = sym_items.len() as u32;
    let strlen = if nsyms == 0 {
        16usize
    } else {
        2 + sym_items.iter().map(|&(_, fid)| m.names[fid as usize].len() + 1).sum::<usize>()
    };
    let strsize = if nsyms == 0 { 16u32 } else { ((strlen + 15) & !15) as u32 };
    let sym_total_bytes = if nsyms == 0 { 16usize } else { (nsyms as usize) * 16 + strsize as usize };

    NativePrePlan { it_ordinal, plan, wf, ex, sym_items, nsyms, strsize, sym_total_bytes }
}

/// Combines `pre`, `uplan`, and optional split code sections into a zero-blob [`NativeImagePlan`].
pub(crate) fn plan_image_for_native(
    m: &ModuleBuf,
    ident: &str,
    pre: NativePrePlan,
    uplan: Option<crate::unwind::Plan>,
    code_sects: Option<CodeSects>,
) -> NativeImagePlan {
    assert!(ident.len() < IDENT_MAX);
    let fixups_len = pre.wf.buf.len() as u32;
    let exports_len = pre.ex.bytes.len() as u32;
    let ubase = (m.rodata.len() as u32 + 15) & !15;
    let usects = uplan.as_ref().map(|p| UnwindSects {
        base: ubase,
        info_len: p.info_len,
        lsda_len: p.bytes.len() as u32 - p.info_len,
    });
    let ro_pad = match &uplan {
        Some(u) => (ubase + u.bytes.len() as u32 + 15) & !15,
        None => ubase,
    };
    let got_size = got_pages(m) * PAGE;
    let le_len = fixups_len + exports_len + pre.sym_total_bytes as u32;
    let hash_off = (88 + ident.len() as u32 + 1 + 3) & !3;
    let mut wh = W { buf: Vec::new(), base: 0, patches: Vec::new() };
    header(m, &mut wh, fixups_len, exports_len, &pre.plan, usects, code_sects, pre.nsyms, pre.strsize);
    let text_off = ((wh.buf.len() as u32) + 15) & !15;
    wh.pad_to(4);
    let mut wc = W { buf: Vec::new(), base: 0, patches: Vec::new() };
    codedir(ident, hash_off, &mut wc);
    let data_pad = pre.plan.total;
    NativeImagePlan {
        pre,
        uplan,
        code_sects,
        wh,
        wc,
        ubase,
        text_off,
        ro_pad,
        data_pad,
        fixups_len,
        le_len,
        hash_off,
        got_size,
    }
}

impl NativeImagePlan {
    pub(crate) fn layout(&self, total_words: u64, entry_off: u32) -> [u64; N_LAYOUT] {
        let shape = Shape {
            text_off: self.text_off,
            ro_pad: self.ro_pad,
            data_pad: self.data_pad,
            got_size: self.got_size,
            tvars_rel: self.pre.plan.tvars_off,
        };
        crate::cpu::link::layout_of(total_words, entry_off, &shape, self.le_len, self.hash_off, self.fixups_len)
    }

    /// Writes all static Mach-O sections directly into `out` (zero intermediate `blob` copy) and returns
    /// `(data_relocs, unwind_recs)` ready for `reloc::apply` and `unwind::apply`.
    pub(crate) fn write_into_out(self, m: &ModuleBuf, l: &[u64; N_LAYOUT], out: &mut [u8]) -> (Vec<[u32; 4]>, Vec<[u32; 4]>) {
        let Self { mut pre, uplan, code_sects, mut wh, mut wc, ubase, ro_pad, data_pad, fixups_len, .. } = self;
        let exports_len = pre.ex.bytes.len() as u32;
        let cold_split = code_sects.filter(|cs| cs.has_cold()).map(|cs| (cs.cold_off, cs.cold_sect_idx()));

        // 1. Mach-O header at file offset 0.
        crate::cpu::link::image_patch(&mut wh.buf, &wh.patches, l);
        out[..wh.buf.len()].copy_from_slice(&wh.buf);

        // 2. `__LINKEDIT`: chained fixups, export trie, and local symbol table.
        let le_off = l[LF_LE_OFF as usize] as usize;
        crate::cpu::link::image_patch(&mut pre.wf.buf, &pre.wf.patches, l);
        out[le_off..le_off + fixups_len as usize].copy_from_slice(&pre.wf.buf);
        if !pre.ex.bytes.is_empty() {
            let ex_off = le_off + fixups_len as usize;
            out[ex_off..ex_off + exports_len as usize].copy_from_slice(&pre.ex.bytes);
        }
        if pre.nsyms > 0 {
            let sym_le_at = fixups_len + exports_len;
            let sym_out_off = le_off + sym_le_at as usize;
            let str_out_off = sym_out_off + (pre.nsyms as usize) * 16;
            out[str_out_off] = b' ';
            out[str_out_off + 1] = 0;
            let text_off = l[LF_TEXT_OFF as usize];
            let vm_hi = ((VM_BASE >> 32) as u32).to_le_bytes();
            let build_nlist = |sx: u32, word_off: u32| -> [u8; 16] {
                let mut e = [0u8; 16];
                e[0..4].copy_from_slice(&sx.to_le_bytes());
                e[4] = 0x0E; // N_SECT
                e[5] = match cold_split {
                    Some((cold_off, cold_sect)) if word_off.saturating_mul(4) >= cold_off => cold_sect,
                    _ => 1, // __text
                };
                let n_val_lo = (text_off + 4 * word_off as u64) as u32;
                e[8..12].copy_from_slice(&n_val_lo.to_le_bytes());
                e[12..16].copy_from_slice(&vm_hi);
                e
            };
            if pre.nsyms >= 2048 {
                let mut str_offs = Vec::with_capacity(pre.sym_items.len());
                let mut strx = 2u32;
                for &(_, fid) in &pre.sym_items {
                    str_offs.push(strx);
                    strx += m.names[fid as usize].len() as u32 + 1;
                }
                let out_ptr = out.as_mut_ptr() as usize;
                let names = &m.names;
                let sym_items = &pre.sym_items;
                par_chunks(concorde_cpu::shared_pool(), sym_items.len(), 1024, &|lo, hi| {
                    let bp = out_ptr as *mut u8;
                    for idx in lo..hi {
                        let (word_off, fid) = sym_items[idx];
                        let sx = str_offs[idx];
                        let name = names[fid as usize].as_bytes();
                        let ent = sym_out_off + idx * 16;
                        let str_at = str_out_off + sx as usize;
                        let nlist = build_nlist(sx, word_off);
                        // SAFETY: each `idx` owns a disjoint 16-byte `nlist_64` and disjoint string slice.
                        unsafe {
                            std::ptr::copy_nonoverlapping(nlist.as_ptr(), bp.add(ent), 16);
                            std::ptr::copy_nonoverlapping(name.as_ptr(), bp.add(str_at), name.len());
                            *bp.add(str_at + name.len()) = 0;
                        }
                    }
                });
            } else {
                let mut strx = 2usize;
                for (idx, &(word_off, fid)) in pre.sym_items.iter().enumerate() {
                    let name = m.names[fid as usize].as_bytes();
                    let ent = sym_out_off + idx * 16;
                    let nlist = build_nlist(strx as u32, word_off);
                    out[ent..ent + 16].copy_from_slice(&nlist);
                    out[str_out_off + strx..str_out_off + strx + name.len()].copy_from_slice(name);
                    out[str_out_off + strx + name.len()] = 0;
                    strx += name.len() + 1;
                }
            }
        }

        // 3. Ad-hoc `CodeDirectory` template at `LF_SIG_OFF`.
        let sig_off = l[LF_SIG_OFF as usize] as usize;
        crate::cpu::link::image_patch(&mut wc.buf, &wc.patches, l);
        out[sig_off..sig_off + wc.buf.len()].copy_from_slice(&wc.buf);

        // 4. `__DATA_CONST,__got`.
        if !pre.it_ordinal.is_empty() {
            let got_off = l[LF_GOT_OFF as usize] as usize;
            let n = pre.it_ordinal.len() as u64;
            for i in 0..n {
                let next = if i + 1 < n && (i + 1) % GOT_PER_PAGE != 0 { 2u64 } else { 0 };
                let off = got_off + (i as usize) * 8;
                out[off..off + 8].copy_from_slice(&(pre.it_ordinal[i as usize] as u64 | next << 51 | 1u64 << 63).to_le_bytes());
            }
        }

        // 5. `__TEXT,__const` + `__unwind_info` / `__gcc_except_tab`.
        let ro_off = l[LF_RO_OFF as usize] as usize;
        if let Some(u) = &uplan {
            par_copy_bytes(&mut out[ro_off..ro_off + m.rodata.len()], &m.rodata);
            let u_off = ro_off + ubase as usize;
            par_copy_bytes(&mut out[u_off..u_off + u.bytes.len()], &u.bytes);
            crate::cpu::link::image_patch(&mut out[u_off..u_off + u.bytes.len()], &u.patches, l);
        } else if ro_pad > 0 {
            par_copy_bytes(&mut out[ro_off..ro_off + m.rodata.len()], &m.rodata);
        }

        // 6. `__DATA` (`__data`, `__thread_vars`, `__thread_data`, `__thread_bss`).
        if data_pad > 0 {
            let data_off = l[LF_DATA_OFF as usize] as usize;
            pre.plan.write_into(m, &mut out[data_off..data_off + data_pad as usize]);
        }

        let mut unwind_recs = uplan.map_or_else(Vec::new, |u| u.recs);
        if !pre.ex.recs.is_empty() {
            unwind_recs.extend_from_slice(&pre.ex.recs);
        }
        (pre.plan.relocs, unwind_recs)
    }
}

/// Builds a Mach-O image template directly from `NativeLayout`'s final per-function word offsets (`fn_word_off`)
/// and exact `NativeUnwind` plan (`uplan`). Used by unit tests; `compile_native_macho` uses [`NativeImagePlan`]
/// to write directly into the final output buffer without an intermediate `blob`.
#[cfg(test)]
pub(crate) fn build_image_for_native(
    m: &ModuleBuf,
    ident: &str,
    funcs: Option<&Funcs>,
    uplan: Option<crate::unwind::Plan>,
    live_ids: &[bool],
    fn_word_off: &[u32],
) -> Image {
    assert!(ident.len() < IDENT_MAX);
    let mut regions = Vec::with_capacity(6);
    let mut patches = Vec::new();
    let mut wf = W { buf: Vec::new(), base: 0, patches: Vec::new() };
    let it = import_table(m);
    let plan = plan_data(m, &it, funcs);
    fixups(m, &plan, &it, &mut wf);
    let fixups_len = wf.buf.len() as u32;

    let kept_at = |f: u32| {
        let live = live_ids.get(f as usize).copied().unwrap_or(false);
        fn_word_off.get(f as usize).copied().filter(|&o| live && o != u32::MAX)
    };
    let ex = export_trie(exports(m, kept_at), fixups_len);
    let exports_len = ex.bytes.len() as u32;

    let ubase = (m.rodata.len() as u32 + 15) & !15;
    let usects = uplan.as_ref().map(|p| UnwindSects {
        base: ubase,
        info_len: p.info_len,
        lsda_len: p.bytes.len() as u32 - p.info_len,
    });
    let ro_pad = match &uplan {
        Some(u) => (ubase + u.bytes.len() as u32 + 15) & !15,
        None => ubase,
    };
    let got_size = got_pages(m) * PAGE;

    // Symbol table (`LC_SYMTAB`) using direct `fn_word_off[fid]` in `R_SYM` records, ordered by ascending word offset.
    let mut sym_items: Vec<(u32, u32)> = Vec::with_capacity(m.names.len().min(m.n_funcs)); // (word_off, fid)
    for (fid, name) in m.names.iter().enumerate().take(m.n_funcs) {
        if !name.is_empty()
            && live_ids.get(fid).copied().unwrap_or(false)
            && let Some(&w) = fn_word_off.get(fid).filter(|&&o| o != u32::MAX)
        {
            sym_items.push((w, fid as u32));
        }
    }
    sym_items.sort_unstable();
    sym_items.dedup_by_key(|x| x.0);
    let nsyms = sym_items.len() as u32;
    let strlen = if nsyms == 0 {
        16usize
    } else {
        2 + sym_items.iter().map(|&(_, fid)| m.names[fid as usize].len() + 1).sum::<usize>()
    };
    let strsize = if nsyms == 0 { 16u32 } else { ((strlen + 15) & !15) as u32 };
    let sym_total_bytes = if nsyms == 0 { 16usize } else { (nsyms as usize) * 16 + strsize as usize };

    let le_len = fixups_len + exports_len + sym_total_bytes as u32;
    let hash_off = (88 + ident.len() as u32 + 1 + 3) & !3;
    let mut wh = W { buf: Vec::new(), base: 0, patches: Vec::new() };
    header(m, &mut wh, fixups_len, exports_len, &plan, usects, None, nsyms, strsize);
    let text_off = ((wh.buf.len() as u32) + 15) & !15;
    wh.pad_to(4);

    let hdr_len = wh.buf.len();
    let le_start = hdr_len;
    let cd_start = le_start + le_len as usize;
    let mut wc = W { buf: Vec::new(), base: cd_start, patches: Vec::new() };
    codedir(ident, hash_off, &mut wc);
    let got_start = cd_start + wc.buf.len();
    let got_len = m.imports.len() * 8;
    let ro_start = got_start + got_len;
    let has_ro = uplan.is_some() || ro_pad > 0;
    let ro_region_len = if has_ro { ro_pad as usize } else { 0 };
    let data_start = ro_start + ro_region_len;
    let data_pad = plan.total;
    let total_blob = data_start + data_pad as usize;

    patches.append(&mut wh.patches);
    regions.push([0, hdr_len as u32, LF_ZERO as u32, 0]);
    for p in &mut wf.patches {
        p[0] += le_start as u32;
    }
    patches.append(&mut wf.patches);
    regions.push([le_start as u32, le_len, LF_LE_OFF as u32, 0]);
    patches.append(&mut wc.patches);
    regions.push([cd_start as u32, wc.buf.len() as u32, LF_SIG_OFF as u32, 0]);
    if !m.imports.is_empty() {
        regions.push([got_start as u32, got_len as u32, LF_GOT_OFF as u32, 0]);
    }
    if let Some(u) = &uplan {
        let at = (ro_start + ubase as usize) as u32;
        patches.extend(u.patches.iter().map(|p| [p[0] + at, p[1], p[2], p[3]]));
        regions.push([ro_start as u32, ro_pad, LF_RO_OFF as u32, 0]);
    } else if ro_pad > 0 {
        regions.push([ro_start as u32, ro_pad, LF_RO_OFF as u32, 0]);
    }
    if data_pad > 0 {
        regions.push([data_start as u32, data_pad, LF_DATA_OFF as u32, 0]);
    }

    let mut blob = vec![0u8; total_blob];
    blob[..hdr_len].copy_from_slice(&wh.buf);
    blob[le_start..le_start + fixups_len as usize].copy_from_slice(&wf.buf);
    if !ex.bytes.is_empty() {
        let ex_off = le_start + fixups_len as usize;
        blob[ex_off..ex_off + exports_len as usize].copy_from_slice(&ex.bytes);
    }
    blob[cd_start..cd_start + wc.buf.len()].copy_from_slice(&wc.buf);
    if !it.ordinal.is_empty() {
        let n = it.ordinal.len() as u64;
        for i in 0..n {
            let next = if i + 1 < n && (i + 1) % GOT_PER_PAGE != 0 { 2u64 } else { 0 };
            let off = got_start + (i as usize) * 8;
            blob[off..off + 8].copy_from_slice(&(it.ordinal[i as usize] as u64 | next << 51 | 1u64 << 63).to_le_bytes());
        }
    }
    if let Some(u) = &uplan {
        par_copy_bytes(&mut blob[ro_start..ro_start + m.rodata.len()], &m.rodata);
        let u_off = ro_start + ubase as usize;
        par_copy_bytes(&mut blob[u_off..u_off + u.bytes.len()], &u.bytes);
    } else if ro_pad > 0 {
        par_copy_bytes(&mut blob[ro_start..ro_start + m.rodata.len()], &m.rodata);
    }
    if data_pad > 0 {
        plan.write_into(m, &mut blob[data_start..data_start + data_pad as usize]);
    }

    // Write local symbol table entries (`nlist_64` + string table) and collect `R_SYM` records (parallel when large).
    let mut sym_recs = vec![[0u32; 4]; sym_items.len()];
    if nsyms > 0 {
        let sym_le_at = fixups_len + exports_len;
        let sym_blob_off = le_start + sym_le_at as usize;
        let str_blob_off = sym_blob_off + (nsyms as usize) * 16;
        blob[str_blob_off] = b' ';
        blob[str_blob_off + 1] = 0;
        let vm_hi = (VM_BASE >> 32) as u32;
        if nsyms >= 2048 {
            let mut str_offs = Vec::with_capacity(sym_items.len());
            let mut strx = 2u32;
            for &(_, fid) in &sym_items {
                str_offs.push(strx);
                strx += m.names[fid as usize].len() as u32 + 1;
            }
            let blob_ptr = blob.as_mut_ptr() as usize;
            let recs_ptr = sym_recs.as_mut_ptr() as usize;
            let names = &m.names;
            par_chunks(concorde_cpu::shared_pool(), sym_items.len(), 1024, &|lo, hi| {
                let bp = blob_ptr as *mut u8;
                let rp = recs_ptr as *mut [u32; 4];
                for idx in lo..hi {
                    let (word_off, fid) = sym_items[idx];
                    let sx = str_offs[idx];
                    let name = names[fid as usize].as_bytes();
                    let ent = sym_blob_off + idx * 16;
                    let str_at = str_blob_off + sx as usize;
                    // SAFETY: each `idx` owns a disjoint 16-byte `nlist_64` slot, disjoint string slice, and `sym_recs[idx]`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(sx.to_le_bytes().as_ptr(), bp.add(ent), 4);
                        *bp.add(ent + 4) = 0x0E; // N_SECT
                        *bp.add(ent + 5) = 1;    // __text
                        std::ptr::write_bytes(bp.add(ent + 6), 0, 6);
                        std::ptr::copy_nonoverlapping(vm_hi.to_le_bytes().as_ptr(), bp.add(ent + 12), 4);
                        std::ptr::copy_nonoverlapping(name.as_ptr(), bp.add(str_at), name.len());
                        *bp.add(str_at + name.len()) = 0;
                        *rp.add(idx) = [sym_le_at + (idx as u32) * 16 + 8, crate::unwind::R_SYM, word_off, 0];
                    }
                }
            });
        } else {
            let mut strx = 2usize;
            for (idx, &(word_off, fid)) in sym_items.iter().enumerate() {
                let name = m.names[fid as usize].as_bytes();
                let ent = sym_blob_off + idx * 16;
                blob[ent..ent + 4].copy_from_slice(&(strx as u32).to_le_bytes());
                blob[ent + 4] = 0x0E; // N_SECT
                blob[ent + 5] = 1;    // __text
                blob[ent + 6..ent + 8].copy_from_slice(&0u16.to_le_bytes());
                blob[ent + 8..ent + 12].copy_from_slice(&0u32.to_le_bytes());
                blob[ent + 12..ent + 16].copy_from_slice(&vm_hi.to_le_bytes());
                blob[str_blob_off + strx..str_blob_off + strx + name.len()].copy_from_slice(name);
                blob[str_blob_off + strx + name.len()] = 0;
                strx += name.len() + 1;
                sym_recs[idx] = [sym_le_at + (idx as u32) * 16 + 8, crate::unwind::R_SYM, word_off, 0];
            }
        }
    }

    let mut unwind_recs = uplan.map_or_else(Vec::new, |u| u.recs);
    unwind_recs.reserve(ex.recs.len() + sym_recs.len());
    unwind_recs.extend_from_slice(&ex.recs);
    unwind_recs.extend_from_slice(&sym_recs);

    Image {
        blob,
        regions,
        patches,
        text_off,
        ro_pad,
        data_pad,
        fixups_len,
        le_len,
        hash_off,
        got_size,
        relocs: plan.relocs,
        tvars_rel: plan.tvars_off,
        unwind_recs,
        error: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_symbol_table_matches_serial_reference_bit_for_bit() {
        let n_funcs = 6_000usize;
        let mut starts = Vec::with_capacity(n_funcs);
        let mut live = Vec::with_capacity(n_funcs);
        let mut ffo = Vec::with_capacity(n_funcs + 1);
        let mut of_id = Vec::with_capacity(n_funcs + 1);
        let mut names: Vec<Box<str>> = Vec::with_capacity(n_funcs + 1);
        for i in 0..n_funcs {
            let first = (i * 4) as u32;
            starts.push(first);
            live.push(i % 7 != 0);
            ffo.push(first);
            of_id.push(i as u32);
            if i % 11 == 0 {
                names.push(Box::from(""));
            } else {
                names.push(format!("concorde_sym_{i:05}_payload").into_boxed_str());
            }
        }
        // Alias id pointing at function 1's `first_op`: must deduplicate to smaller id 1.
        ffo.push(starts[1]);
        of_id.push(1);
        names.push(Box::from("duplicate_alias_must_not_win"));

        let mut fs_with_of_id = Funcs::default();
        fs_with_of_id.starts = starts.clone();
        fs_with_of_id.live = live.clone();
        fs_with_of_id.of_id = of_id;
        let mut fs_no_of_id = Funcs::default();
        fs_no_of_id.starts = starts.clone();
        fs_no_of_id.live = live.clone();
        let at = 0x1230u32;

        let ref_plan = plan_symbols_raw(&names, &ffo, &fs_no_of_id, false);
        assert!(ref_plan.nsyms >= 4096, "expected >= 4096 live named symbols, got {}", ref_plan.nsyms);
        let mut ref_bytes = vec![0u8; ref_plan.total_bytes];
        let ref_recs = write_symbols_raw(&names, &fs_no_of_id, &ref_plan, at, &mut ref_bytes, false);
        assert!(!ref_bytes.windows(b"duplicate_alias_must_not_win".len()).any(|w| w == b"duplicate_alias_must_not_win"));

        for fs in [&fs_with_of_id, &fs_no_of_id] {
            let plan = plan_symbols_raw(&names, &ffo, fs, true);
            // Poison buffer with 0xAA to prove every byte (including NULs and alignment padding) is written.
            let mut par_bytes = vec![0xAAu8; plan.total_bytes];
            let par_recs = write_symbols_raw(&names, fs, &plan, at, &mut par_bytes, true);
            assert_eq!((plan.nsyms, plan.strsize), (ref_plan.nsyms, ref_plan.strsize));
            assert_eq!(par_bytes, ref_bytes);
            assert_eq!(par_recs, ref_recs);
        }
    }

    #[test]
    fn overlapped_plan_image_matches_serial_bit_for_bit() {
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = crate::demos::landing_pads(&ctx).expect("landing_pads");
        // Ensure names and exports are populated alongside personality + landing pads.
        m.names = (0..m.n_funcs).map(|i| format!("_lp_fn_{i:03}").into_boxed_str()).collect();
        m.exports.push(("_lp_entry".to_string(), 0));
        let fs = Funcs::all(&m);

        let mut ser_shape = None;
        let ser = plan_image_with_far_inner(&m, "test_img", Some(&fs), false, false, &mut |sh, le| {
            ser_shape = Some((sh, le));
        })
        .into_image(&m, Some(&fs));

        let mut par_shape = None;
        let par = plan_image_with_far_inner(&m, "test_img", Some(&fs), false, true, &mut |sh, le| {
            par_shape = Some((sh, le));
        })
        .into_image(&m, Some(&fs));

        assert_eq!(par_shape, ser_shape);
        assert_eq!(par_shape.unwrap().1, ser.le_len as u64);
        assert_eq!(par.blob, ser.blob);
        assert_eq!(par.regions, ser.regions);
        assert_eq!(par.patches, ser.patches);
        assert_eq!(par.relocs, ser.relocs);
        assert_eq!(par.unwind_recs, ser.unwind_recs);
        assert_eq!(
            (par.text_off, par.ro_pad, par.data_pad, par.fixups_len, par.le_len, par.hash_off, par.got_size),
            (ser.text_off, ser.ro_pad, ser.data_pad, ser.fixups_len, ser.le_len, ser.hash_off, ser.got_size),
        );
    }

    #[test]
    fn wave97_macho_weak_import_chained_fixups_and_live_dyld_resolution() {
        use crate::builder::FuncBuilder;
        use crate::ir::{Caps, ModuleBuf};
        use crate::opcodes::*;
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 4, blocks: 8 }).unwrap();
        let imp_miss = m.import("_concorde_w97_no_such_weak_sym");
        m.weaken_import(imp_miss);
        let imp_live = m.import("_getpid");
        m.weaken_import(imp_live);
        let _imp_strong = m.import("_exit");
        let main_f = m.declare_func();
        m.entry_func = main_f.0;
        {
            let mut b = FuncBuilder::new(&mut m, main_f, 0);
            let p_miss = b.slot(TY_PTR);
            let p_live = b.slot(TY_PTR);
            b.got_addr(p_miss, imp_miss);
            b.got_addr(p_live, imp_live);
            let zero = b.konst_new(TY_I64, 0);
            let bad = b.new_block();
            let ok = b.new_block();
            // Fail if missing weak sym != NULL OR present weak sym (_getpid) == NULL.
            b.jmp_cmp(OP_JMP_NE, TY_I64, p_miss, zero, bad);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, p_live, zero, bad);
            b.br(ok);
            b.place(ok);
            let rc42 = b.konst_new(TY_I64, 42);
            b.ret_val(TY_I64, rc42);
            b.place(bad);
            let rc1 = b.konst_new(TY_I64, 1);
            b.ret_val(TY_I64, rc1);
            b.finish();
        }

        // Verify `dyld_chained_import` bit 8 (`weak_import`) and `lib_ordinal` (`0xFE` flat lookup vs `1` libSystem)
        // in BOTH `macho::fixups` and `libout::build_chained_fixups`.
        let it = import_table(&m);
        let d = plan_data(&m, &it, None);
        let mut w = W { buf: Vec::new(), base: 0, patches: Vec::new() };
        fixups(&m, &d, &it, &mut w);
        let imports_off = u32::from_le_bytes(w.buf[8..12].try_into().unwrap()) as usize;
        let read_entry = |buf: &[u8], off: usize, i: usize| {
            u32::from_le_bytes(buf[off + 4 * i..off + 4 * i + 4].try_into().unwrap())
        };
        let e0 = read_entry(&w.buf, imports_off, 0);
        let e1 = read_entry(&w.buf, imports_off, 1);
        let e2 = read_entry(&w.buf, imports_off, 2);
        assert_eq!(e0 & 0x1FF, 0x1FE, "weak missing import must encode flat-lookup 0xFE + weak bit 0x100");
        assert_eq!(e1 & 0x1FF, 0x1FE, "weak present import must encode flat-lookup 0xFE + weak bit 0x100");
        assert_eq!(e2 & 0x1FF, 0x001, "strong import must encode libSystem ordinal 1 + weak bit 0");

        let md = crate::libout::plan_macho_data(&m, &it, None, 0x4000);
        let cdylib_fx = crate::libout::build_chained_fixups(&m, &md, &it, 0x4000, 4, 1, 2, 2, 1, 0x4000, 0x8000);
        let cd_off = u32::from_le_bytes(cdylib_fx[8..12].try_into().unwrap()) as usize;
        assert_eq!(read_entry(&cdylib_fx, cd_off, 0) & 0x1FF, 0x1FE);
        assert_eq!(read_entry(&cdylib_fx, cd_off, 1) & 0x1FF, 0x1FE);
        assert_eq!(read_entry(&cdylib_fx, cd_off, 2) & 0x1FF, 0x001);

        // Execute live on macOS ARM64 under `dyld` to prove missing weak sym resolves to NULL and `_getpid` to non-NULL!
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let dir = std::env::temp_dir().join(format!("concorde_w97_weak_{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let exe = dir.join("weak_test");
            let be = crate::cpu::CpuBackend::new().dead_strip(false);
            be.compile(&m, exe.to_str().unwrap()).expect("compile weak_import Mach-O");
            let st = std::process::Command::new(&exe).status().expect("run weak_import Mach-O");
            let _ = std::fs::remove_dir_all(&dir);
            assert_eq!(st.code(), Some(42), "dyld must bind missing weak import to NULL and _getpid to non-NULL");
        }
    }
}
