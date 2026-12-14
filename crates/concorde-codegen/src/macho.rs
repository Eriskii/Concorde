//! CPU side of the Mach-O writer: builds the position-independent "static image" (headers, chained fixups,
//! CodeDirectory header, GOT, data) plus patch/region tables. Every field that depends on the code size is a patch
//! `value = addend + layout[field]` applied on the GPU (`cg_image_patch`), and each region is copied to
//! `layout[field] + addend` by `cg_image_copy`. See `IR.md` for the layout.

use crate::ir::ModuleBuf;
use crate::macho_fixups::{DataPlan, ImportTable, PAGE, import_table, plan_data};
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

/// The symbol table (`LC_SYMTAB`): one local `N_SECT` symbol per function the image keeps that has a name
/// (`ModuleBuf::names`), in code order, then the strings. It follows the chained fixups in `__LINKEDIT`.
struct Syms {
    /// The nlists, then the string table (16-aligned in all).
    bytes: Vec<u8>,
    nsyms: u32,
    strsize: u32,
    /// `R_SYM` records of the nlists' addresses, relative to `__LINKEDIT`.
    recs: Vec<[u32; 4]>,
}

/// The symbols of the functions `funcs` keeps, for a symbol table at byte `at` of `__LINKEDIT`.
fn symbols(m: &ModuleBuf, funcs: &Funcs, at: u32) -> Syms {
    // (function, id) of each named function the image keeps, in code order (the first id of a function counts).
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs.min(m.names.len())];
    let mut kept: Vec<(u32, u32)> = Vec::new();
    let has_of_id = funcs.of_id.len() >= ffo.len();
    for (id, (name, &first)) in m.names.iter().zip(ffo).enumerate() {
        if name.is_empty() {
            continue;
        }
        let r = if has_of_id {
            let r = funcs.of_id[id];
            if r != u32::MAX && funcs.starts[r as usize] == first { Some(r as usize) } else { None }
        } else {
            funcs.starts.binary_search(&first).ok()
        };
        if let Some(r) = r
            && funcs.live[r]
        {
            kept.push((r as u32, id as u32));
        }
    }
    kept.sort_unstable();
    kept.dedup_by_key(|x| x.0);
    let nsyms = kept.len();
    if nsyms == 0 {
        return Syms { bytes: vec![0; 16], nsyms: 0, strsize: 0, recs: vec![] };
    }
    // The string table starts with " \0" (as ld64's), then each name and its NUL.
    let strlen = 2 + kept.iter().map(|&(_, id)| m.names[id as usize].len() + 1).sum::<usize>();
    let strsize = strlen.next_multiple_of(8);
    let total = (16 * nsyms + strsize).next_multiple_of(16);
    let mut bytes = vec![0u8; total];
    let (syms, strs) = bytes.split_at_mut(16 * nsyms);
    strs[0] = b' ';
    let mut recs = Vec::with_capacity(nsyms);
    let mut s = 2;
    for (i, (nl, &(r, id))) in syms.as_chunks_mut::<16>().0.iter_mut().zip(&kept).enumerate() {
        let name = m.names[id as usize].as_bytes();
        // n_strx; n_type N_SECT (local), n_sect 1 (`__text`), n_desc 0; n_value `VM_BASE` plus the code offset, whose
        // low half `R_SYM` fills in.
        nl[0..4].copy_from_slice(&(s as u32).to_le_bytes());
        nl[4..8].copy_from_slice(&[0x0E, 1, 0, 0]);
        nl[12..16].copy_from_slice(&((VM_BASE >> 32) as u32).to_le_bytes());
        recs.push([at + 16 * i as u32 + 8, crate::unwind::R_SYM, funcs.starts[r as usize], 0]);
        strs[s..s + name.len()].copy_from_slice(name);
        s += name.len() + 1;
    }
    Syms { bytes, nsyms: nsyms as u32, strsize: strsize as u32, recs }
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
    sy: &Syms,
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
    w.u32(sy.nsyms);
    w.patch(4, false, LF_LE_OFF, sym_off + 16 * sy.nsyms);
    w.u32(if sy.nsyms == 0 { 16 } else { sy.strsize });
    w.u32(0xB); // LC_DYSYMTAB: every symbol is local
    w.u32(80);
    for v in [0, sy.nsyms, sy.nsyms, 0, sy.nsyms, 0] {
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
    let mut blob = Vec::new();
    let mut regions = Vec::new();
    let mut patches = Vec::new();
    let add = |blob: &mut Vec<u8>, regions: &mut Vec<[u32; 4]>, bytes: &[u8], field: u8, addend: u32| {
        regions.push([blob.len() as u32, bytes.len() as u32, field as u32, addend]);
        blob.extend_from_slice(bytes);
    };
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
    let no_syms = Syms { bytes: vec![], nsyms: 0, strsize: 0, recs: vec![] };
    let mut wh = W { buf: Vec::new(), base: 0, patches: Vec::new() };
    header(m, &mut wh, fixups_len, exports_len, &plan, usects, &no_syms);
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
    let sy = match fs {
        Some(f) if !m.names.is_empty() => symbols(m, f, fixups_len + exports_len),
        _ => Syms { bytes: vec![0; 16], nsyms: 0, strsize: 0, recs: vec![] },
    };
    drop(sp);
    wf.buf.extend_from_slice(&ex.bytes);
    wf.buf.extend_from_slice(&sy.bytes);
    let le_len = wf.buf.len() as u32;
    let hash_off = (88 + ident.len() as u32 + 1 + 3) & !3;
    let mut wh = W { buf: Vec::new(), base: 0, patches: Vec::new() };
    header(m, &mut wh, fixups_len, exports_len, &plan, usects, &sy);
    assert_eq!(((wh.buf.len() as u32) + 15) & !15, text_off, "the header's length depends on the symbols");
    wh.pad_to(4);
    blob.reserve(
        wh.buf.len() + wf.buf.len() + 20 + hash_off as usize + m.imports.len() * 8 + ro_pad as usize + plan.total as usize,
    );
    patches.append(&mut wh.patches);
    add(&mut blob, &mut regions, &wh.buf, LF_ZERO, 0);

    let base = blob.len();
    for p in &mut wf.patches {
        p[0] += base as u32;
    }
    patches.append(&mut wf.patches);
    add(&mut blob, &mut regions, &wf.buf, LF_LE_OFF, 0);

    let base = blob.len();
    let mut wc = W { buf: Vec::new(), base, patches: Vec::new() };
    codedir(ident, hash_off, &mut wc);
    patches.append(&mut wc.patches);
    add(&mut blob, &mut regions, &wc.buf, LF_SIG_OFF, 0);

    if !m.imports.is_empty() {
        let n = m.imports.len() as u64;
        let got_start = blob.len() as u32;
        for i in 0..n {
            let next = if i + 1 < n && (i + 1) % GOT_PER_PAGE != 0 { 2u64 } else { 0 };
            blob.extend_from_slice(&(it.ordinal[i as usize] as u64 | next << 51 | 1u64 << 63).to_le_bytes());
        }
        regions.push([got_start, (n * 8) as u32, LF_GOT_OFF as u32, 0]);
    }
    let mut unwind_recs = if let Some(u) = uplan {
        let ro_start = blob.len();
        let at = (ro_start + ubase as usize) as u32;
        patches.extend(u.patches.iter().map(|p| [p[0] + at, p[1], p[2], p[3]]));
        blob.extend_from_slice(&m.rodata);
        blob.resize(ro_start + ubase as usize, 0);
        blob.extend_from_slice(&u.bytes);
        blob.resize(ro_start + ro_pad as usize, 0);
        regions.push([ro_start as u32, ro_pad, LF_RO_OFF as u32, 0]);
        u.recs
    } else {
        if ro_pad > 0 {
            let ro_start = blob.len();
            blob.extend_from_slice(&m.rodata);
            blob.resize(ro_start + ro_pad as usize, 0);
            regions.push([ro_start as u32, ro_pad, LF_RO_OFF as u32, 0]);
        }
        Vec::new()
    };
    unwind_recs.extend_from_slice(&ex.recs);
    unwind_recs.extend_from_slice(&sy.recs);
    let data_pad = plan.total;
    if data_pad > 0 {
        add(&mut blob, &mut regions, &plan.bytes, LF_DATA_OFF, 0);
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
