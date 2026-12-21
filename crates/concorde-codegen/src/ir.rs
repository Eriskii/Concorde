//! The codegen IR container: flat struct-of-arrays in shared GPU buffers (see `IR.md`).
//!
//! The frontend writes ops straight into the buffers (`ModuleBuf::push`), so no upload step is needed.

use concorde_gpu::{GpuBuffer, MetalContext};

use crate::opcodes::*;

include!(concat!(env!("OUT_DIR"), "/stencil_meta.rs"));

/// The landing pad of a call op (`Call`, `CallInd`, `CallExt`) is in its `b`: block id + 1, 0 for none; this bit marks a
/// catching landing pad (`catch_unwind`) rather than a cleanup (`IR.md`, "Unwinding").
pub const LPAD_CATCH: u32 = 1 << 31;

/// One IR operation, 16 bytes. `d`, `a`, `b` meanings per opcode are documented in `IR.md`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Op {
    pub code: u8,
    pub ty: u8,
    pub flags: u16,
    pub d: u32,
    pub a: u32,
    pub b: u32,
}

/// What a pointer-sized static (a rebase fixup in `__DATA`) points at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RelocTarget {
    /// Code: the function's entry plus `addend` bytes.
    Func(FuncId),
    /// An offset into the rodata image (`add_rodata`), plus `addend`.
    Rodata(u32),
    /// An offset into the data image (`add_data`), plus `addend`.
    Data(u32),
}

/// An 8-byte slot at `at` in the data image that dyld fills with `target` plus the ASLR slide.
#[derive(Clone, Copy, Debug)]
pub struct Reloc {
    pub at: u32,
    pub target: RelocTarget,
    pub addend: u32,
}

/// A thread-local variable: where its initial bytes live (`__thread_data`, or `__thread_bss` when `zero`).
#[derive(Clone, Copy, Debug)]
pub struct Tlv {
    pub zero: bool,
    /// Offset inside `tdata` (initialized) or `tbss` (zero-initialized).
    pub off: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Caps {
    pub ops: usize,
    pub funcs: usize,
    pub blocks: usize,
}

/// A whole program: all functions' ops back to back, plus function/block tables, data and imports.
pub struct ModuleBuf {
    pub ops: GpuBuffer<Op>,
    pub n_ops: usize,
    /// First op (the `Prologue`) of each function.
    pub func_first_op: GpuBuffer<u32>,
    pub n_funcs: usize,
    /// First op of each block (global block ids).
    pub block_first_op: GpuBuffer<u32>,
    pub n_blocks: usize,
    pub entry_func: u32,
    /// Upper bound on the code size in words (sum of per-opcode maxima), tracked while pushing.
    pub bound_words: u64,
    pub rodata: Vec<u8>,
    pub data: Vec<u8>,
    /// Imported symbols (with the leading underscore), libSystem's unless `import_lib` names another library; import
    /// `i` has GOT entry `i`.
    pub imports: Vec<String>,
    /// Native libraries the executable loads after libSystem (`LC_LOAD_DYLIB` by install name, bind ordinals 2, 3,
    /// ..), and the ordinal of each import one of them defines (by name; any other import is libSystem's, 1).
    pub dylibs: Vec<String>,
    pub import_lib: std::collections::HashMap<String, u8>,
    /// Rebase fixups for statics holding pointers (see `add_reloc`).
    pub relocs: Vec<Reloc>,
    /// Thread-local variables (`add_tlv`), their initial image and the zero-initialized size.
    pub tlvs: Vec<Tlv>,
    pub tdata: Vec<u8>,
    /// Pointers in the thread-local template (`add_tdata_reloc`): `at` is an offset into `tdata`. Each thread's copy
    /// starts from the template as dyld rebased it.
    pub tdata_relocs: Vec<Reloc>,
    pub tbss_len: u32,
    /// The personality routine of the landing pads (`set_personality`) and the data offset of the pointer to it; a
    /// module with one gets `__unwind_info` and LSDAs.
    pub personality: Option<(FuncId, u32)>,
    /// Items of the data image as `(offset, length)`, in offset order, where a frontend lists them (lowering's merge
    /// does). A dead-stripping back end (`strip.rs`) then keeps a function a relocation points at only when kept code
    /// addresses that relocation's item; relocations outside every listed item always count.
    pub data_items: Vec<(u32, u32)>,
    /// What a frontend measured of the functions while it wrote their ops (lowering's merge does), so the back end
    /// need not read those ops before it emits them (`Measured`).
    pub measured: Option<Box<Measured>>,
    /// Symbol names by function id, as the symbol table spells them (the Mach-O leading underscore included; empty: no
    /// symbol). The image gets one local symbol per function it keeps that has a name (`macho.rs`, `LC_SYMTAB`), which is
    /// what backtraces print.
    pub names: Vec<Box<str>>,
    /// Exported function symbols (`(name, FuncId.0)` with the Mach-O leading underscore included) emitted into
    /// `LC_DYLD_EXPORTS_TRIE` and rooted against dead-stripping so native dylibs linked with `-undefined dynamic_lookup`
    /// can call back into compiled code. Empty when no symbols are exported (zero overhead).
    pub exports: Vec<(String, u32)>,
    /// Exported data symbols (`(name, data_off)`) for `#[no_mangle]`/`#[export_name]` statics in `m.data`.
    /// Empty on normal `bin` builds (zero overhead).
    pub data_exports: Vec<(String, u32)>,
    /// Static native archive/object paths (`.a` / `.o`) linked in-memory on ELF64 targets (`-l static=...`).
    /// Empty on normal builds (zero overhead).
    pub static_archives: Vec<std::path::PathBuf>,
    /// What the executable keeps (`Funcs::reachable`), worked out ahead by the frontend (lowering does, to name only
    /// those functions): a dead-stripping back end takes it instead of working it out again. Whatever changes the ops
    /// after that must drop it.
    pub strip_plan: Option<Box<crate::strip::Funcs>>,
    /// Vtable method relocation entries `(data_reloc_off, trait_method_def)` for `tk::DYN` vtable method slots `>= 3`
    /// only (never drop glue at slot 0, size/align, or supertrait vptrs). Consumed by whole-program VFE in `strip.rs`
    /// and `macho_fixups.rs` whenever `virt_called` is non-empty.
    pub vtable_method_relocs: Vec<(u32, u32)>,
    /// Indexed by `trait_method_def`: whether any code in the closed program invokes or reifies that virtual trait
    /// method. Empty when VFE is inactive.
    pub virt_called: Vec<bool>,
}

/// The functions whose ops fill `ops[lo..hi]` (one after the other, each from its `Prologue`), measured by the frontend
/// that wrote them: per function its instruction words (the sum of `StencilCheck::op_words` over its ops), whether a
/// call in it has a landing pad, and what it refers to. A change to a function's ops after that is announced with
/// `forget`.
#[derive(Default)]
pub struct Measured {
    pub lo: u32,
    pub hi: u32,
    /// The functions, in op order.
    pub funcs: Vec<MeasuredFn>,
    /// Their references, in pieces (`MeasuredFn::refs`): a function id (`Call`, `FuncAddr`), or a data offset with
    /// `REF_DATA` set (`GlobalAddr` of the data image).
    pub refs: Vec<Vec<u32>>,
}

/// Marks a data offset among `Measured::refs`.
pub const REF_DATA: u32 = 1 << 31;
/// Marks a thread-local variable index (`OP_TLSADDR`) among `Measured::refs`.
pub const REF_TLV: u32 = 1 << 30;

/// One function of `Measured`.
#[derive(Clone, Copy, Default, Debug)]
pub struct MeasuredFn {
    pub first: u32,
    pub id: u32,
    /// Words of all its ops; `u32::MAX` once forgotten (the back end measures it again).
    pub words: u32,
    pub pads: bool,
    /// `refs[piece][lo..hi]`.
    pub refs: (u32, u32, u32),
}

impl Measured {
    /// The id of the function whose ops start at `first`, if listed (forgotten or not).
    pub fn id_at(&self, first: u32) -> Option<u32> {
        let i = self.funcs.partition_point(|f| f.first < first);
        self.funcs.get(i).filter(|f| f.first == first).map(|f| f.id)
    }

    /// Announces that the ops of the function starting at op `first` changed: it is measured again.
    pub fn forget(&mut self, first: u32) {
        let i = self.funcs.partition_point(|f| f.first < first);
        if let Some(f) = self.funcs.get_mut(i).filter(|f| f.first == first) {
            f.words = u32::MAX;
        }
    }
}

impl ModuleBuf {
    pub fn new(ctx: &MetalContext, caps: Caps) -> Result<Self, String> {
        Ok(ModuleBuf {
            ops: ctx.alloc_buffer(caps.ops)?,
            n_ops: 0,
            func_first_op: ctx.alloc_buffer(caps.funcs)?,
            n_funcs: 0,
            block_first_op: ctx.alloc_buffer(caps.blocks)?,
            n_blocks: 0,
            entry_func: 0,
            bound_words: 0,
            rodata: Vec::new(),
            data: Vec::new(),
            imports: Vec::new(),
            dylibs: Vec::new(),
            import_lib: Default::default(),
            relocs: Vec::new(),
            tlvs: Vec::new(),
            tdata: Vec::new(),
            tdata_relocs: Vec::new(),
            tbss_len: 0,
            personality: None,
            data_items: Vec::new(),
            measured: None,
            names: Vec::new(),
            exports: Vec::new(),
            data_exports: Vec::new(),
            static_archives: Vec::new(),
            strip_plan: None,
            vtable_method_relocs: Vec::new(),
            virt_called: Vec::new(),
        })
    }

    #[inline]
    pub fn push(&mut self, op: Op) {
        assert!(self.n_ops < self.ops.len(), "IR op capacity ({}) exceeded", self.ops.len());
        self.bound_words += op_bound(&op) as u64;
        self.ops.as_mut_slice()[self.n_ops] = op;
        self.n_ops += 1;
    }

    /// Reserve a function id; its first op is set by `FuncBuilder`.
    pub fn declare_func(&mut self) -> FuncId {
        assert!(self.n_funcs < self.func_first_op.len(), "function capacity exceeded");
        self.n_funcs += 1;
        FuncId(self.n_funcs as u32 - 1)
    }

    pub fn new_block(&mut self) -> Block {
        assert!(self.n_blocks < self.block_first_op.len(), "block capacity exceeded");
        self.n_blocks += 1;
        Block(self.n_blocks as u32 - 1)
    }

    pub fn place_block(&mut self, b: Block) {
        self.block_first_op.as_mut_slice()[b.0 as usize] = self.n_ops as u32;
    }

    pub fn import(&mut self, name: &str) -> Import {
        if let Some(i) = self.imports.iter().position(|n| n == name) {
            return Import(i as u32);
        }
        self.imports.push(name.to_string());
        Import(self.imports.len() as u32 - 1)
    }

    /// Export function `f` under symbol `name` (Mach-O leading underscore or ELF raw name).
    pub fn add_export(&mut self, name: &str, f: FuncId) {
        assert!((f.0 as usize) < self.n_funcs, "export of an undeclared function");
        self.exports.push((name.to_string(), f.0));
    }

    /// Export static data at byte offset `data_off` inside `self.data` under symbol `name`.
    pub fn add_data_export(&mut self, name: &str, data_off: u32) {
        assert!((data_off as usize) <= self.data.len(), "data export offset out of range");
        self.data_exports.push((name.to_string(), data_off));
    }

    /// Append read-only data (aligned to `align`), returning its offset in the rodata image.
    pub fn add_rodata(&mut self, bytes: &[u8], align: usize) -> u32 {
        while !self.rodata.len().is_multiple_of(align) {
            self.rodata.push(0);
        }
        let off = self.rodata.len() as u32;
        self.rodata.extend_from_slice(bytes);
        off
    }

    /// Append writable initialized data.
    pub fn add_data(&mut self, bytes: &[u8], align: usize) -> u32 {
        while !self.data.len().is_multiple_of(align) {
            self.data.push(0);
        }
        let off = self.data.len() as u32;
        self.data.extend_from_slice(bytes);
        off
    }

    /// Declare that the 8 bytes at data offset `at` (8-aligned, inside `data`) hold a pointer to `target + addend`.
    /// dyld rebases it at load time (chained `DYLD_CHAINED_PTR_64`), so ASLR works. The bytes already in `data` there
    /// are ignored. Pointers to code are resolved by the back end after layout (`cg_reloc`).
    pub fn add_reloc(&mut self, at: u32, target: RelocTarget, addend: u32) {
        assert!(at.is_multiple_of(8) && at as usize + 8 <= self.data.len(), "reloc outside the data image");
        assert!(
            !matches!(target, RelocTarget::Func(f) if f.0 as usize >= self.n_funcs),
            "reloc to an undeclared function"
        );
        assert!(self.relocs.len() < (1 << 24), "too many relocations");
        self.relocs.push(Reloc { at, target, addend });
    }

    /// Declare a thread-local of `size` bytes (alignment at most 16): initialized from `init` if given (padded with
    /// zeros), else zero. Returns its index for `TlsAddr`. Needs `import("__tlv_bootstrap")`, done here.
    pub fn add_tlv(&mut self, init: Option<&[u8]>, size: u32, align: u32) -> u32 {
        assert!(align.is_power_of_two() && align <= 16 && init.is_none_or(|b| b.len() <= size as usize));
        self.import("__tlv_bootstrap");
        let (zero, off) = if let Some(b) = init {
            while !self.tdata.len().is_multiple_of(align as usize) {
                self.tdata.push(0);
            }
            let off = self.tdata.len() as u32;
            self.tdata.extend_from_slice(b);
            self.tdata.resize(off as usize + size as usize, 0);
            (false, off)
        } else {
            self.tbss_len = self.tbss_len.next_multiple_of(align);
            let off = self.tbss_len;
            self.tbss_len += size;
            (true, off)
        };
        self.tlvs.push(Tlv { zero, off });
        self.tlvs.len() as u32 - 1
    }

    /// Declares that the 8 bytes at offset `at` of the thread-local template (`tdata`) are a pointer (`add_reloc`).
    pub fn add_tdata_reloc(&mut self, at: u32, target: RelocTarget, addend: u32) {
        assert!(at.is_multiple_of(8) && at as usize + 8 <= self.tdata.len(), "reloc outside the thread-local template");
        self.tdata_relocs.push(Reloc { at, target, addend });
    }

    pub fn ops(&self) -> &[Op] {
        &self.ops.as_slice()[..self.n_ops]
    }

    /// Makes `f` (a C-ABI function of this module: std's `rust_eh_personality`) the personality routine of every
    /// landing pad: the executable gets `__unwind_info` and an LSDA per function with landing pads, and a pointer to `f`
    /// in `__DATA` for the unwind table's personality array.
    pub fn set_personality(&mut self, f: FuncId) {
        let at = self.add_data(&[0; 8], 8);
        self.add_reloc(at, RelocTarget::Func(f), 0);
        self.personality = Some((f, at));
    }
}

/// Maximum op-index distance for short 19-bit conditional branches (`K_B19`, +-1 MiB = +-262,144 words).
/// Since every IR op emits at most 20 words (`OP_COPYN`/`OP_MEMCPY` loop <= 20w, largest stencil <= 17w),
/// `8192 * 20 = 163,840 < 262,144` words — mathematically guaranteed never to overflow `K_B19`.
pub const SHORT_BR_OPS: u32 = 8192;

/// Code-size threshold (in 32-bit instruction words = 128 MiB) at or above which ARM64 `BL`/`B` (`K_B26`, +-128 MiB)
/// can no longer reach across `.text` and near direct calls (`OP_CALL`/`OP_TAILCALL` with `flags & 7 == 0`) are
/// promoted to far `adrp`/`add x16` + `blr`/`br x16` (`sub = 1`, +-4 GiB).
pub const FAR_CALL_WORDS: u32 = 1 << 25;

/// Returns `op` with `sub = 1` (far call) when `far_calls` is true and `op` is a near direct call (`OP_CALL` or
/// `OP_TAILCALL` with `flags & 7 == 0`).
#[inline]
pub fn with_far_call(mut op: Op, far_calls: bool) -> Op {
    if far_calls && is_near_call(&op) {
        op.flags |= 1;
    }
    op
}

/// Whether `op` is a near direct call (`OP_CALL` or `OP_TAILCALL` with `flags & 7 == 0`).
#[inline]
pub fn is_near_call(op: &Op) -> bool {
    matches!(op.code, OP_CALL | OP_TAILCALL) && (op.flags & 7) == 0
}

/// Safe near-call word reach after selectively widening any subset of `near_calls` (`+2` words each, `+16` slack for
/// tailcall epilogue offset). Any near call whose probe distance `< safe_far_reach` is mathematically guaranteed to
/// stay within `far_threshold` even if every other near call widens; returns `0` (promote all) on tiny thresholds.
#[inline]
pub fn safe_far_reach(far_threshold: u32, near_calls: u64) -> u32 {
    far_threshold.saturating_sub((2 * near_calls).min(u32::MAX as u64) as u32).saturating_sub(16)
}

/// Whether `op` at index `gid` is a redundant unconditional branch to the next non-`OP_NOP` op (within 4 ops) in the
/// same function (`b .+4`), which elides to 0 instruction words.
#[inline]
pub fn is_fallthrough_br(
    ops: &[Op],
    op: &Op,
    gid: usize,
    end: usize,
    block_first: &[u32],
    next_ok: impl Fn(usize) -> bool,
) -> bool {
    if op.code != OP_BR || op.ty != TY_I8 || (op.flags & 7) != 0 {
        return false;
    }
    let Some(&target) = block_first.get(op.a as usize) else {
        return false;
    };
    let t = target as usize;
    if t <= gid || t >= end || t - gid > 4 {
        return false;
    }
    for j in (gid + 1)..t {
        if !next_ok(j) || ops[j].code != OP_NOP {
            return false;
        }
    }
    next_ok(t) && ops[t].code != OP_PROLOGUE
}

/// Promotes intra-function conditional branches whose target block is within `SHORT_BR_OPS` ops to their 1-word
/// `K_B19` variant (`sub |= 4`: direct `cbz`/`cbnz`/`b.<cond>` instead of `skip + b26`).
#[inline]
pub fn with_short_branch(mut op: Op, gid: usize, start: usize, end: usize, block_first: &[u32]) -> Op {
    let sub = op.flags & 7;
    let tb = match op.code {
        OP_JMPNZ | OP_JMPZ if sub == 0 => op.b,
        OP_BR_OVF if sub <= 2 => op.b,
        OP_JMP_EQ..=OP_JMP_SLE if sub <= 1 => op.d,
        _ => return op,
    };
    if let Some(&target) = block_first.get(tb as usize) {
        let t = target as usize;
        if t >= start && t < end && t.abs_diff(gid) < SHORT_BR_OPS as usize {
            op.flags |= 4;
        }
    }
    op
}

/// Upper bound on the words op `op` emits (`bound_words`).
/// Near direct calls (`OP_CALL`/`OP_TAILCALL` with `flags & 7 == 0`) keep their near stencil widths (1 / 3 words) so
/// `< 128 MiB` binaries preserve identical bounds and LSDA `uleb128` widths; back ends add `+2` words per promoted call
/// when far-call promotion activates (`FAR_CALL_WORDS`).
pub fn op_bound(op: &Op) -> u32 {
    let base = match op.code {
        OP_CONST => 5,
        OP_COPYN | OP_MEMCPY => copy_words(op.b),
        OP_CALL if (op.flags & 7) == 0 => 1,
        OP_TAILCALL if (op.flags & 7) == 0 => 3,
        OP_TLSADDR if (op.flags & 7) <= 2 => 5,
        c => MAX_WORDS[c as usize] as u32,
    };
    base + u32::from(((op.flags >> FLAG_FD_SHIFT) & 7) != 0 && (op.flags & FLAG_REG_ONLY_D) == 0)
}

/// Whether `OP_COPYN` of 16 bytes can use 2-word direct `ldp x0, x1, [sp, #a]; stp x0, x1, [sp, #d]`.
#[inline]
pub fn is_copyn_16_fast(op: &Op) -> bool {
    op.code == OP_COPYN && op.b == 16 && (op.a & 7) == 0 && (op.d & 7) == 0 && op.a <= 504 && op.d <= 504
}

/// Exact instruction word count emitted for `OP_COPYN` / `OP_MEMCPY` of `n` bytes:
/// unrolled 32 B chunks for `< 128 B` (`n >> 5 < 4`), compact 4-insn `ldp`/`stp`/`subs`/`b.ne` loop for `>= 128 B`,
/// plus a 16 B `ldr`/`str q0` chunk and 8/4/2/1 B tail pairs (capped at 18 words for any `u32` `n`).
#[inline]
pub fn copy_words(n: u32) -> u32 {
    let q32 = n >> 5;
    let has16 = (n >> 4) & 1;
    let tail = ((n >> 3) & 1) + ((n >> 2) & 1) + ((n >> 1) & 1) + (n & 1);
    let body = if q32 >= 4 { 5 + u32::from(q32 >= 65536) } else { 2 * q32 };
    2 + body + 2 * (has16 + tail)
}

#[inline]
pub fn copy_words_op(op: &Op) -> u32 {
    if is_copyn_16_fast(op) { 2 } else { copy_words(op.b) }
}

pub fn copy_chunks(n: u32) -> u32 {
    (n >> 5) + ((n >> 3) & 3) + ((n >> 2) & 1) + ((n >> 1) & 1) + (n & 1)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FuncId(pub u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block(pub u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Import(pub u32);
/// A frame slot: byte offset from `sp`.
pub type Slot = u32;
