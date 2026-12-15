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

/// The ids the image itself reads tables with: the entry function, the personality and the functions statics point
/// at must exist (each back end fails with the same message otherwise; ops are checked where they are emitted).
pub fn check_ids(m: &ModuleBuf) -> Result<(), String> {
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let ok = |f: u32| ffo.get(f as usize).is_some_and(|&o| (o as usize) < m.n_ops);
    if !ok(m.entry_func) {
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

/// Export trie (`LC_DYLD_EXPORTS_TRIE`, `0x8000_0033`): compressed radix trie mapping exported symbol names to their
/// `__TEXT`-relative image offsets (`R_EXPORT`, 5-byte fixed ULEB128). Follows the chained fixups in `__LINKEDIT`.
struct ExportTrie {
    /// Trie bytes padded to 8 bytes (empty when no symbols are exported).
    bytes: Vec<u8>,
    /// `R_EXPORT` records for each terminal's 5-byte ULEB128 address, relative to `__LINKEDIT`.
    recs: Vec<[u32; 4]>,
}

struct TrieNode<'a> {
    op: Option<u32>,
    edges: Vec<(&'a [u8], usize)>,
}

fn build_trie_node<'a>(nodes: &mut Vec<TrieNode<'a>>, items: &[(&'a [u8], u32)], prefix_len: usize) -> usize {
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

/// Builds the export trie for live exported functions of `m`, placed at byte `at` of `__LINKEDIT`.
fn export_trie(m: &ModuleBuf, funcs: Option<&Funcs>, at: u32) -> ExportTrie {
    if m.exports.is_empty() {
        return ExportTrie { bytes: Vec::new(), recs: Vec::new() };
    }
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let mut items: Vec<(&[u8], u32)> = Vec::with_capacity(m.exports.len());
    for (name, f) in &m.exports {
        let b = name.as_bytes();
        if b.is_empty() || b.contains(&0) {
            continue;
        }
        let Some(&first) = ffo.get(*f as usize) else { continue };
        let live = match funcs {
            None => true,
            Some(fs) => {
                if (*f as usize) < fs.of_id.len() {
                    let r = fs.of_id[*f as usize];
                    r == u32::MAX || fs.live[r as usize]
                } else {
                    fs.holder(first).is_none_or(|r| fs.live[r])
                }
            }
        };
        if live {
            items.push((b, first));
        }
    }
    if items.is_empty() {
        return ExportTrie { bytes: Vec::new(), recs: Vec::new() };
    }
    items.sort_unstable();
    items.dedup_by_key(|x| x.0);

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
        if let Some(op) = node.op {
            bytes.push(6); // terminalSize = 1 (flags) + 5 (fixed-width ULEB128 image offset)
            bytes.push(0); // EXPORT_SYMBOL_FLAGS_KIND_REGULAR
            let addr_pos = bytes.len() as u32;
            bytes.extend_from_slice(&[0; 5]);
            recs.push([at + addr_pos, crate::unwind::R_EXPORT | (5 << 8), op, 0]);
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
    /// Total 16-aligned byte length of nlists + string table (`16` when `nsyms == 0`).
    total_bytes: usize,
}

const SYM_CHUNK: usize = 2048;

impl SymPlan {
    fn empty() -> Self {
        SymPlan { kept: Vec::new(), chunk_str_bases: Vec::new(), nsyms: 0, strsize: 0, total_bytes: 16 }
    }
}

/// Plans the symbol table of the functions `funcs` keeps (100% deterministic code order, smallest id per function).
fn plan_symbols(m: &ModuleBuf, funcs: &Funcs) -> SymPlan {
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs.min(m.names.len())];
    plan_symbols_raw(&m.names, ffo, funcs)
}

fn plan_symbols_raw(names: &[Box<str>], ffo: &[u32], funcs: &Funcs) -> SymPlan {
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
    if nsyms >= 4096 {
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
    SymPlan { kept, chunk_str_bases, nsyms: nsyms as u32, strsize: strsize as u32, total_bytes }
}

/// Writes the planned nlist + string table directly into pre-zeroed `dst` (at byte `at` of `__LINKEDIT`) and returns
/// the `R_SYM` code-offset records, parallelizing across `shared_pool()` for `nsyms >= 4096`.
fn write_symbols_into(m: &ModuleBuf, funcs: &Funcs, plan: &SymPlan, at: u32, dst: &mut [u8]) -> Vec<[u32; 4]> {
    write_symbols_raw(&m.names, funcs, plan, at, dst)
}

fn write_symbols_raw(names: &[Box<str>], funcs: &Funcs, plan: &SymPlan, at: u32, dst: &mut [u8]) -> Vec<[u32; 4]> {
    let nsyms = plan.kept.len();
    assert!(dst.len() >= plan.total_bytes);
    if nsyms == 0 {
        return Vec::new();
    }
    let sym_bytes = 16 * nsyms;
    dst[sym_bytes] = b' ';
    let mut recs = vec![[0u32; 4]; nsyms];
    let hi_vm = ((VM_BASE >> 32) as u32).to_le_bytes();
    let write_chunk = |c: usize, syms_ptr: *mut u8, strs_ptr: *mut u8, recs_ptr: *mut [u32; 4]| {
        let lo = c * SYM_CHUNK;
        let hi = (lo + SYM_CHUNK).min(nsyms);
        let mut s = plan.chunk_str_bases[c];
        for (i, &(r, id)) in plan.kept[lo..hi].iter().enumerate() {
            let idx = lo + i;
            let name = names[id as usize].as_bytes();
            // SAFETY: chunk `c` owns disjoint ranges `syms[lo*16..hi*16]`, `strs[base..base+len]`, and `recs[lo..hi]`.
            unsafe {
                let nl = syms_ptr.add(idx * 16);
                std::ptr::copy_nonoverlapping((s as u32).to_le_bytes().as_ptr(), nl, 4);
                std::ptr::copy_nonoverlapping([0x0Eu8, 1, 0, 0].as_ptr(), nl.add(4), 4);
                std::ptr::copy_nonoverlapping(hi_vm.as_ptr(), nl.add(12), 4);
                std::ptr::copy_nonoverlapping(name.as_ptr(), strs_ptr.add(s), name.len());
                *recs_ptr.add(idx) = [at + 16 * idx as u32 + 8, crate::unwind::R_SYM, funcs.starts[r as usize], 0];
            }
            s += name.len() + 1;
        }
    };
    let n_chunks = plan.chunk_str_bases.len();
    let syms_base = dst.as_mut_ptr() as usize;
    let strs_base = unsafe { dst.as_mut_ptr().add(sym_bytes) } as usize;
    let recs_base = recs.as_mut_ptr() as usize;
    if nsyms >= 4096 {
        par_chunks(concorde_cpu::shared_pool(), n_chunks, 1, &|lo_c, hi_c| {
            for c in lo_c..hi_c {
                write_chunk(c, syms_base as *mut u8, strs_base as *mut u8, recs_base as *mut [u32; 4]);
            }
        });
    } else {
        for c in 0..n_chunks {
            write_chunk(c, syms_base as *mut u8, strs_base as *mut u8, recs_base as *mut [u32; 4]);
        }
    }
    recs
}

/// Where the unwind tables went: after the rodata (16-aligned), `__unwind_info` then `__gcc_except_tab`.
#[derive(Clone, Copy, Default)]
struct UnwindSects {
    base: u32,
    info_len: u32,
    lsda_len: u32,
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

fn header(
    m: &ModuleBuf,
    w: &mut W,
    fixups_len: u32,
    exports_len: u32,
    d: &DataPlan,
    u: Option<UnwindSects>,
    nsyms: u32,
    strsize: u32,
) {
    let ro = !m.rodata.is_empty();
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
    let nsect = 1 + ro as u32 + n_usect + (got > 0) as u32 + n_dsect;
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
    let ntext = 1 + ro as u32 + n_usect;
    segment(w, "__TEXT", ntext, 0, 5, [V::Fixed(VM_BASE), V::Field(LF_TS), V::Fixed(0), V::Field(LF_TS)]);
    section(w, "__text", "__TEXT", (LF_TEXT_VM, 0), Err(LF_TEXT_SECT_SIZE), Some((LF_TEXT_OFF, 0)), 2, 0x8000_0400);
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
        // Lib ordinal (1: libSystem; 2..: `ModuleBuf::dylibs`), name offset.
        let lib = m.import_lib.get(*s).copied().unwrap_or(1) as u32;
        w.u32(lib | (o << 9));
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

/// The image template of `m`, every function kept.
pub fn build_image(m: &ModuleBuf, ident: &str) -> Image {
    build_image_with(m, ident, None, &mut |_, _| {})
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

/// The image template of `m` for the functions `funcs` keeps (`strip.rs`; every function when `None`; only the unwind
/// tables depend on which functions the image keeps), giving `shape` the image's `Shape` as soon as it is known (after the data plan, the fixups and the
/// unwind plan, before the symbols: about half the template's time), with a bound of `Image::le_len`.
pub fn build_image_with(m: &ModuleBuf, ident: &str, funcs: Option<&Funcs>, shape: &mut dyn FnMut(Shape, u64)) -> Image {
    build_image_with_far(m, ident, funcs, m.bound_words >= crate::ir::FAR_CALL_WORDS as u64, shape)
}

pub(crate) fn build_image_with_far(
    m: &ModuleBuf,
    ident: &str,
    funcs: Option<&Funcs>,
    may_be_far: bool,
    shape: &mut dyn FnMut(Shape, u64),
) -> Image {
    assert!(ident.len() < IDENT_MAX);
    let mut regions = Vec::with_capacity(6);
    let mut patches = Vec::new();
    // Every function when the caller did not say which the image keeps (only looked for when needed).
    let all = (funcs.is_none() && (m.personality.is_some() || !m.names.is_empty())).then(|| Funcs::all(m));
    let fs = funcs.or(all.as_ref());
    // Fixups first: its length is needed by the header.
    let mut wf = W { buf: Vec::new(), base: 0, patches: Vec::new() };
    let sp = concorde_cpu::trace::span("image: imports, plan data");
    let it = import_table(m);
    let plan = plan_data(m, &it, fs);
    fixups(m, &plan, &it, &mut wf);
    drop(sp);
    let fixups_len = wf.buf.len() as u32;
    let ex = export_trie(m, fs, fixups_len);
    let exports_len = ex.bytes.len() as u32;

    // The unwind tables follow the rodata in its region (`LF_RO_OFF`), so the layout does not change shape.
    let ubase = (m.rodata.len() as u32 + 15) & !15;
    let sp = concorde_cpu::trace::span("image: unwind plan");
    let uplan = m.personality.zip(fs).map(|((_, at), f)| crate::unwind::plan_with_far(m, ubase, at, f, may_be_far));
    drop(sp);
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
    // The header's length does not depend on the symbols (its load commands have fixed sizes): the shape is known.
    let mut wh = W { buf: Vec::new(), base: 0, patches: Vec::new() };
    header(m, &mut wh, fixups_len, exports_len, &plan, usects, 0, 0);
    let text_off = ((wh.buf.len() as u32) + 15) & !15;
    let ro_pad = match &uplan {
        Some(u) => (ubase + u.bytes.len() as u32 + 15) & !15,
        None => ubase,
    };
    let got_size = got_pages(m) * PAGE;
    // (`symbols`: 16 bytes and the name with its NUL per named function, the string table's first two bytes, padding.)
    let le_bound =
        fixups_len as u64 + exports_len as u64 + 48 + m.names.iter().map(|n| 17 + n.len() as u64).sum::<u64>();
    shape(Shape { text_off, ro_pad, data_pad: plan.total, got_size, tvars_rel: plan.tvars_off }, le_bound);

    let sp = concorde_cpu::trace::span("image: symbols");
    let sym_plan = match fs {
        Some(f) if !m.names.is_empty() => plan_symbols(m, f),
        _ => SymPlan::empty(),
    };
    drop(sp);
    let le_len = fixups_len + exports_len + sym_plan.total_bytes as u32;
    let hash_off = (88 + ident.len() as u32 + 1 + 3) & !3;
    let mut wh = W { buf: Vec::new(), base: 0, patches: Vec::new() };
    header(m, &mut wh, fixups_len, exports_len, &plan, usects, sym_plan.nsyms, sym_plan.strsize);
    assert_eq!(((wh.buf.len() as u32) + 15) & !15, text_off, "the header's length depends on the symbols");
    wh.pad_to(4);

    // Pre-compute every region's exact offset inside one single pre-sized `blob` allocation so symbols are written
    // in-place in parallel and large `rodata` / `unwind` / `data` regions copy once in parallel.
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
    let mut blob = vec![0u8; total_blob];

    patches.append(&mut wh.patches);
    blob[..hdr_len].copy_from_slice(&wh.buf);
    regions.push([0, hdr_len as u32, LF_ZERO as u32, 0]);

    for p in &mut wf.patches {
        p[0] += le_start as u32;
    }
    patches.append(&mut wf.patches);
    blob[le_start..le_start + fixups_len as usize].copy_from_slice(&wf.buf);
    if !ex.bytes.is_empty() {
        let ex_off = le_start + fixups_len as usize;
        blob[ex_off..ex_off + exports_len as usize].copy_from_slice(&ex.bytes);
    }
    let sym_recs = match fs {
        Some(f) if sym_plan.nsyms > 0 => {
            let sym_off = le_start + (fixups_len + exports_len) as usize;
            write_symbols_into(
                m,
                f,
                &sym_plan,
                fixups_len + exports_len,
                &mut blob[sym_off..sym_off + sym_plan.total_bytes],
            )
        }
        _ => Vec::new(),
    };
    regions.push([le_start as u32, le_len, LF_LE_OFF as u32, 0]);

    patches.append(&mut wc.patches);
    blob[cd_start..cd_start + wc.buf.len()].copy_from_slice(&wc.buf);
    regions.push([cd_start as u32, wc.buf.len() as u32, LF_SIG_OFF as u32, 0]);

    if !m.imports.is_empty() {
        let n = m.imports.len() as u64;
        for i in 0..n {
            let next = if i + 1 < n && (i + 1) % GOT_PER_PAGE != 0 { 2u64 } else { 0 };
            let off = got_start + (i as usize) * 8;
            blob[off..off + 8]
                .copy_from_slice(&(it.ordinal[i as usize] as u64 | next << 51 | 1u64 << 63).to_le_bytes());
        }
        regions.push([got_start as u32, got_len as u32, LF_GOT_OFF as u32, 0]);
    }
    let mut unwind_recs = if let Some(u) = uplan {
        let at = (ro_start + ubase as usize) as u32;
        patches.extend(u.patches.iter().map(|p| [p[0] + at, p[1], p[2], p[3]]));
        par_copy_bytes(&mut blob[ro_start..ro_start + m.rodata.len()], &m.rodata);
        let u_off = ro_start + ubase as usize;
        par_copy_bytes(&mut blob[u_off..u_off + u.bytes.len()], &u.bytes);
        regions.push([ro_start as u32, ro_pad, LF_RO_OFF as u32, 0]);
        u.recs
    } else {
        if ro_pad > 0 {
            par_copy_bytes(&mut blob[ro_start..ro_start + m.rodata.len()], &m.rodata);
            regions.push([ro_start as u32, ro_pad, LF_RO_OFF as u32, 0]);
        }
        Vec::new()
    };
    unwind_recs.reserve(ex.recs.len() + sym_recs.len());
    unwind_recs.extend_from_slice(&ex.recs);
    unwind_recs.extend_from_slice(&sym_recs);
    if data_pad > 0 {
        par_copy_bytes(&mut blob[data_start..data_start + plan.bytes.len()], &plan.bytes);
        regions.push([data_start as u32, data_pad, LF_DATA_OFF as u32, 0]);
    }
    let tvars_rel = plan.tvars_off;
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
        tvars_rel,
        unwind_recs,
        error,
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

        // Serial reference implementation.
        let mut kept: Vec<(u32, u32)> = Vec::new();
        for (id, (name, &first)) in names.iter().zip(&ffo).enumerate() {
            if name.is_empty() {
                continue;
            }
            if let Ok(r) = starts.binary_search(&first)
                && live[r]
            {
                kept.push((r as u32, id as u32));
            }
        }
        kept.sort_unstable();
        kept.dedup_by_key(|x| x.0);
        let strlen = 2 + kept.iter().map(|&(_, id)| names[id as usize].len() + 1).sum::<usize>();
        let strsize = strlen.next_multiple_of(8);
        let total = (16 * kept.len() + strsize).next_multiple_of(16);
        let mut ref_bytes = vec![0u8; total];
        let (syms, strs) = ref_bytes.split_at_mut(16 * kept.len());
        strs[0] = b' ';
        let mut ref_recs = Vec::with_capacity(kept.len());
        let mut s = 2;
        for (i, (nl, &(r, id))) in syms.as_chunks_mut::<16>().0.iter_mut().zip(&kept).enumerate() {
            let name = names[id as usize].as_bytes();
            nl[0..4].copy_from_slice(&(s as u32).to_le_bytes());
            nl[4..8].copy_from_slice(&[0x0E, 1, 0, 0]);
            nl[12..16].copy_from_slice(&((VM_BASE >> 32) as u32).to_le_bytes());
            ref_recs.push([at + 16 * i as u32 + 8, crate::unwind::R_SYM, starts[r as usize], 0]);
            strs[s..s + name.len()].copy_from_slice(name);
            s += name.len() + 1;
        }

        for fs in [&fs_with_of_id, &fs_no_of_id] {
            let plan = plan_symbols_raw(&names, &ffo, fs);
            assert!(plan.nsyms >= 4096, "expected >= 4096 live named symbols, got {}", plan.nsyms);
            let mut par_bytes = vec![0u8; plan.total_bytes];
            let par_recs = write_symbols_raw(&names, fs, &plan, at, &mut par_bytes);
            assert_eq!(plan.nsyms as usize, kept.len());
            assert_eq!(plan.strsize as usize, strsize);
            assert_eq!(par_bytes, ref_bytes);
            assert_eq!(par_recs, ref_recs);
        }
    }
}
