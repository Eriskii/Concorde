//! The codegen IR container: flat struct-of-arrays in shared GPU buffers (see `IR.md`).
//!
//! The frontend writes ops straight into the buffers (`ModuleBuf::push`), so no upload step is needed.

use concorde_gpu::{GpuBuffer, MetalContext};

use crate::opcodes::*;

include!(concat!(env!("OUT_DIR"), "/stencil_meta.rs"));

/// The landing pad of a call op (`Call`, `CallInd`, `CallExt`) is in its `b`: block id + 1, 0 for none; this bit marks a
/// catching landing pad (`catch_unwind`) rather than a cleanup (`IR.md`, "Unwinding").
pub const LPAD_CATCH: u32 = 1 << 31;

/// One IR operation, strictly 16 bytes with 16-byte alignment (`uint4` coalesced GPU/SIMD loads & stores).
/// `d`, `a`, `b` meanings per opcode are documented in `IR.md`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Op {
    pub code: u8,
    pub ty: u8,
    pub flags: u16,
    pub d: u32,
    pub a: u32,
    pub b: u32,
}

const _: () = {
    assert!(std::mem::size_of::<Op>() == 16);
    assert!(std::mem::align_of::<Op>() == 16);
    assert!(std::mem::offset_of!(Op, code) == 0);
    assert!(std::mem::offset_of!(Op, ty) == 1);
    assert!(std::mem::offset_of!(Op, flags) == 2);
    assert!(std::mem::offset_of!(Op, d) == 4);
    assert!(std::mem::offset_of!(Op, a) == 8);
    assert!(std::mem::offset_of!(Op, b) == 12);
};

impl Op {
    /// Packs `self` into a 4-word (`uint4`) representation matching Metal's little-endian layout.
    #[inline]
    pub const fn to_u32x4(self) -> [u32; 4] {
        let w0 = (self.code as u32) | ((self.ty as u32) << 8) | ((self.flags as u32) << 16);
        [w0, self.d, self.a, self.b]
    }

    /// Unpacks a 4-word (`uint4`) representation back into an [`Op`].
    #[inline]
    pub const fn from_u32x4(w: [u32; 4]) -> Self {
        Self {
            code: (w[0] & 0xFF) as u8,
            ty: ((w[0] >> 8) & 0xFF) as u8,
            flags: (w[0] >> 16) as u16,
            d: w[1],
            a: w[2],
            b: w[3],
        }
    }

    /// An addition that stays inside of an object (`IR.md`), which only `concorde-opt` tells from a plain one: the same
    /// op as the plain one, for which there is a stencil.
    #[inline]
    pub fn step_as_plain(&self) -> Option<Op> {
        (matches!(self.code, OP_ADD | OP_ADDI) && self.ty == TY_PTR).then_some(Op { ty: TY_I64, ..*self })
    }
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

/// One relocation inside a [`NativeFn`]'s ARM64 instruction stream (`NativeFn::words`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeReloc {
    /// 1-word direct branch (`bl` when `!is_tail`, `b` when `is_tail`) at `words[word]` targeting `FuncId(func)`.
    /// If `|target - pc| >= ±128 MiB`, the linker automatically routes through an auto-synthesized far veneer
    /// (`adrp x16; add x16; br x16`) within ±128 MiB.
    CallFunc { word: u32, func: u32, is_tail: bool },
    /// 3-word GOT external call starting at `words[word]` (`adrp x16; ldr x16, [x16, #got_lo]; blr/br x16`).
    /// Linker patches `K_ADRP` at `words[word]` and `K_PAGEOFF3` at `words[word + 1]` against `got_vm + 8 * import`.
    CallExt { word: u32, import: u32, is_tail: bool },
    /// 2-word `adrp x{rd}; add x{rd}, x{rd}, #lo` starting at `words[word]` targeting `FuncId(func)`.
    FuncAddr { word: u32, func: u32 },
    /// 2-word `adrp x{rd}; add x{rd}, x{rd}, #lo` starting at `words[word]` targeting `rodata_vm + off`.
    RodataAddr { word: u32, off: u32 },
    /// 2-word `adrp x{rd}; add x{rd}, x{rd}, #lo` starting at `words[word]` targeting `data_vm + off`.
    DataAddr { word: u32, off: u32 },
    /// 2-word GOT load `adrp x{rd}; ldr x{rd}, [x{rd}, #lo]` starting at `words[word]` targeting `got_vm + 8 * import`.
    ExtDataGot { word: u32, import: u32 },
    /// 2-word `adrp x{rd}; add x{rd}, x{rd}, #lo` starting at `words[word]` targeting `data_vm + tvars_rel + 24 * tlv`.
    TlsAddr { word: u32, tlv: u32 },
    /// 2-word `adrp x{rd}; add x{rd}, x{rd}, #lo` starting at `words[word]` targeting `rodata_vm + jmptab`.
    JumpTable { word: u32, jmptab: u32 },
    /// Linux ARM64 ELF Local-Exec Variant-I TLS: patches 2-word `add x{rd}, x{rd}, #tpoff_hi, lsl #12; add x{rd}, x{rd}, #tpoff_lo`
    /// starting at `words[word]` (immediately after `mrs x{rd}, tpidr_el0`).
    Arm64TlsLocalExec { word: u32, tlv: u32 },
    /// Linux ARM64 ELF `.so` GNU2 TLSDESC GOT pair (`adrp x0; ldr x1, [x0, #lo]; add x0, x0, #lo; blr x1`) at `words[word]`.
    Arm64TlsDescGot { word: u32, tlv: u32 },
    /// x86_64 byte-offset `call`/`jmp`/`lea [rip+disp32]` at `bytes[off..off+4]` targeting `FuncId(func)`.
    X64Rel32Func { off: u32, func: u32, is_tail: bool },
    /// x86_64 byte-offset GOT `call`/`jmp`/`mov [rip+disp32]` at `bytes[off..off+4]` targeting `got_vm + 8 * import`.
    X64GotRel32Ext { off: u32, import: u32, is_tail: bool },
    /// x86_64 byte-offset RIP-relative `lea reg, [rip+disp32]` at `bytes[off..off+4]` targeting `rodata_vm + ro_off`.
    X64Rel32Rodata { off: u32, ro_off: u32 },
    /// x86_64 byte-offset RIP-relative `lea reg, [rip+disp32]` at `bytes[off..off+4]` targeting `data_vm + data_off`.
    X64Rel32Data { off: u32, data_off: u32 },
    /// x86_64 byte-offset RIP-relative `lea reg, [rip+disp32]` at `bytes[off..off+4]` targeting `rodata_vm + jmptab`.
    X64Rel32JumpTable { off: u32, jmptab: u32 },
    /// Linux x86_64 ELF Local-Exec Variant-II TLS 32-bit TPREL offset at `bytes[off..off+4]`.
    X64TlsLocalExec { off: u32, tlv: u32 },
    /// Linux x86_64 ELF `.so` GNU2 TLSDESC GOT `disp32` at `bytes[off..off+4]`.
    X64TlsDescGot { off: u32, tlv: u32 },
    /// Darwin x86_64 RIP-relative `lea rdi, [rip+disp32]` at `bytes[off..off+4]` targeting the TLV descriptor
    /// `data_vm + tvars_rel + 24 * tlv`.
    X64TlvDesc { off: u32, tlv: u32 },
}

/// Unwind metadata for a [`NativeFn`], directly encoding Apple ARM64 `__unwind_info` compact unwind and DWARF CFI.
///
/// For `has_fp_lr == true` (`UNWIND_ARM64_MODE_FRAME`), libunwind expects every enabled callee-saved pair to be saved
/// contiguously below `x29` in exact Darwin order: `x19/x20` (`stp x20, x19, [x29, #-16]`), `x21/x22`, `x23/x24`,
/// `x25/x26`, `x27/x28`, then `d8/d9` (`stp d9, d8, [x29, #-next]`), `d10/d11`, `d12/d13`, `d14/d15`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NativeUnwind {
    /// Stack allocation size in bytes (16-byte aligned; used for `UNWIND_ARM64_MODE_FRAMELESS` stack size).
    pub frame_bytes: u32,
    /// Bitmask of saved callee-saved GPRs `x19..=x28` (bits `0..=9`, where bit `i` = `x{19+i}`).
    pub saved_gpr_mask: u16,
    /// Bitmask of saved callee-saved FPRs `d8..=d15` (bits `0..=7`, where bit `i` = `d{8+i}`).
    pub saved_fpr_mask: u8,
    /// Function establishes a frame pointer chain (`stp x29, x30, [sp, #-16]!; mov x29, sp`).
    pub has_fp_lr: bool,
    /// Function is a frameless leaf (`!has_fp_lr`; `LR` remains in `x30`, `frame_bytes` is the `sub sp` size).
    pub frameless: bool,
}

impl NativeUnwind {
    /// Apple ARM64 compact unwind encoding (`mach-o/compact_unwind_encoding.h`) for this function.
    #[inline]
    pub fn compact_unwind_encoding(&self, has_lsda: bool) -> u32 {
        let mut enc = if self.frameless && !self.has_fp_lr {
            // `UNWIND_ARM64_MODE_FRAMELESS`: bits 23..12 hold `stack_size / 16` (max 4095 * 16 = 65520 B).
            let units = (self.frame_bytes >> 4).min(0xFFF);
            0x0200_0000 | (units << 12)
        } else {
            // `UNWIND_ARM64_MODE_FRAME`: bits 0..4 = X19_X20..X27_X28 pairs, bits 8..11 = D8_D9..D14_D15 pairs.
            let mut e = 0x0400_0000u32;
            let gm = self.saved_gpr_mask;
            if (gm & 0b00_0000_0011) != 0 { e |= 0x0001; } // x19_x20
            if (gm & 0b00_0000_1100) != 0 { e |= 0x0002; } // x21_x22
            if (gm & 0b00_0011_0000) != 0 { e |= 0x0004; } // x23_x24
            if (gm & 0b00_1100_0000) != 0 { e |= 0x0008; } // x25_x26
            if (gm & 0b11_0000_0000) != 0 { e |= 0x0010; } // x27_x28
            let fm = self.saved_fpr_mask;
            if (fm & 0b0000_0011) != 0 { e |= 0x0100; } // d8_d9
            if (fm & 0b0000_1100) != 0 { e |= 0x0200; } // d10_d11
            if (fm & 0b0011_0000) != 0 { e |= 0x0400; } // d12_d13
            if (fm & 0b1100_0000) != 0 { e |= 0x0800; } // d14_d15
            e
        };
        if has_lsda {
            enc |= 0x5000_0000; // `UNWIND_HAS_LSDA | UNWIND_PERSONALITY_MASK(1)`
        }
        enc
    }
}

/// One unwinding call site inside a [`NativeFn`], for Apple `__gcc_except_tab` LSDA generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeCallSite {
    /// Word index of the call instruction (`bl` / `blr`) inside `NativeFn::words`.
    pub call_word: u32,
    /// Word index of the landing pad entry inside `NativeFn::words`.
    pub lpad_word: u32,
    /// `true` for a catching landing pad (`catch_unwind`, `LPAD_CATCH` action = 1), `false` for cleanup (action = 0).
    pub is_catch: bool,
}

/// Pre-compiled native machine code for one function, emitted by `concorde-opt` straight into `concorde-codegen`'s
/// linker (bypassing stencil emission for that function while seamlessly coexisting with stencil-emitted functions).
///
/// - On ARM64 (`aarch64-apple-darwin`, `aarch64-unknown-linux-*`): instructions live in `words` (`bytes` is empty).
/// - On x86_64 (`x86_64-unknown-linux-*`, `x86_64-apple-darwin`): instructions live in `bytes` (`words` is empty).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NativeFn {
    pub words: Vec<u32>,
    pub bytes: Vec<u8>,
    pub relocs: Vec<NativeReloc>,
    pub unwind: NativeUnwind,
    pub call_sites: Vec<NativeCallSite>,
}

impl NativeFn {
    /// Returns `true` when this native function holds byte-granular machine code (e.g. x86_64) rather than ARM64 words.
    #[inline]
    pub fn is_byte_code(&self) -> bool {
        !self.bytes.is_empty()
    }

    /// Exact machine-code length in bytes (`bytes.len()` for x86_64, `4 * words.len()` for ARM64).
    #[inline]
    pub fn code_byte_len(&self) -> u32 {
        if !self.bytes.is_empty() {
            self.bytes.len() as u32
        } else {
            (self.words.len() * 4) as u32
        }
    }
}

/// Per-function compiler attribute hints (`ModuleBuf::fn_hints[fid]`), populated under `-O1+` (`mid_opt.any()`).
/// Empty (`0` bytes / `0` ns overhead) on `-O0` / `--fast` / proc-macro hosts.
pub const FN_HINT_INLINE: u8 = 1 << 0;
pub const FN_HINT_INLINE_ALWAYS: u8 = 1 << 1;
pub const FN_HINT_INLINE_NEVER: u8 = 1 << 2;
pub const FN_HINT_COLD: u8 = 1 << 3;
/// Hidden `sret` return pointer passed as `OP_PARAM(TY_PTR, sub=0)` (`AbiReg::Gpr(0)`).
pub const FN_HINT_SRET: u8 = 1 << 4;
/// Internal Rust function whose Rust return type is `bool` (value strictly `0` or `1` in `Gpr(0)`).
pub const FN_HINT_RET_BOOL: u8 = 1 << 5;
/// Function observed hot in a live PGO profile (`--pgo-profile`): pinned inside `__TEXT,__text`
/// (never demoted to `__TEXT,__text_cold`) and kept in exact Stage-4 ExtTSP Hot-Ribbon order ahead of C³.
pub const FN_HINT_PGO_HOT: u8 = 1 << 6;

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
    /// The imports (by name, sorted) that may be missing when the program starts: their GOT entry is null then
    /// (`STB_WEAK` in ELF; Mach-O images are linked against the system they run on, so there it changes nothing).
    pub weak_imports: Vec<String>,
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
    /// Subset of `data_items` (`(offset, length)`, sorted non-overlapping) guaranteed immutable by Rust language
    /// semantics (compile-time evaluated non-`mut`, non-`extern`, non-exported `Freeze` statics such as `LocalKey<T>`,
    /// plus immutable vtables / `Location` / const blobs). Used by `concorde-opt` (`ReadOnlyData`) to devirtualize
    /// function pointers even when `&S` is passed to non-readonly helpers like `LocalKey::with`.
    pub immut_data_items: Vec<(u32, u32)>,
    /// Subset of `data_items` (`(offset, length)`, sorted non-overlapping) representing named Rust `static` items
    /// (`ik::STATIC`). Named non-ZST `static`s MUST keep distinct runtime addresses (e.g. `tracing` callsite identity)
    /// even when immutable (`immut_data_items`) and byte-identical, so `strip::compact_data` pins them against
    /// content-deduplication while still allowing SCCP/devirt to fold loads from `immut_data_items`.
    pub pinned_data_items: Vec<(u32, u32)>,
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
    /// In a library that has something to do when it is loaded: from this offset to its end, `data` holds pointers to
    /// functions for the loader to call, in order. (A program does such things in its entry function.)
    pub init_array: Option<u32>,
    /// The files of native libraries an ELF image is linked with, in order: an archive or object (`.a`, `.o`) is linked
    /// in, a shared library (`.so`) becomes a `DT_NEEDED` entry if it defines something the image imports.
    pub link_files: Vec<std::path::PathBuf>,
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
    /// Vtable method signature entries `(data_reloc_off, trait_method_def, sig_hash)` for closed-world per-instantiation
    /// single-impl vtable devirtualization (keeps cross-trait content-dedup collisions intact; `sig_hash == 0` poisons
    /// `trait_method_def`). Empty when VFE is inactive or after devirt consumes it.
    pub vtable_method_sigs: Vec<(u32, u32, u64)>,
    /// Virtual call sites `(op_idx, trait_method_def, sig_hash)` recorded during lowering when closed-world VFE is
    /// active, consumed by single-implementation vtable devirtualization before reachability/peephole/`concorde-opt`.
    pub virt_call_sites: Vec<(u32, u32, u64)>,
    /// Table of raw ARM64 instruction words referenced by `OP_RAW_A64` (`op.a = start`, `op.b = len`).
    /// Uploaded to Metal GPU on demand (zero overhead when empty).
    pub raw_a64: Vec<u32>,
    /// Optional `(offset, len, align_log2)` items recorded by `add_rodata` for exact alignment-preserving
    /// `strip::merge_rodata` deduplication and string-tail merging.
    pub rodata_items: Vec<(u32, u32, u8)>,
    /// Enable compact EH / LSDA deduplication (`-Oz` / `--compact-eh`). Off by default (zero `-O0` overhead).
    pub compact_eh: bool,
    /// Optional per-function native ARM64 machine code indexed by `FuncId.0`, populated by `concorde-opt` under
    /// `-O1..-O4`/`-Os`/`-Oz`. Empty on `-O0`/`--fast` (`0` overhead). Any `None` slot falls back seamlessly to
    /// `concorde-codegen`'s stencil emitter.
    ///
    /// Callers rely on which registers an optimized function overwrites (`concorde-opt`'s `ipra`). Once the optimizer
    /// has filled this in, a single function may only be replaced by something that never returns; for anything else
    /// compile its callers again, or drop all of them ([`ModuleBuf::replace_native_by_trap`]).
    pub native_fns: Vec<Option<NativeFn>>,
    /// Optional BOLT-style hot/cold `__TEXT.__text` placement order (slice of `FuncId.0`s). Empty on `-O0`/`--fast`.
    pub func_order: Vec<u32>,
    /// Optional per-function stack-frame object boundaries `(off, size)` recorded during lowering under `-O1+`
    /// (`-O1..-O4`/`-Os`/`-Oz`), indexed by `func_frame_objs`. Empty on `-O0`/`--fast` (`0` bytes / `0` ns overhead).
    pub frame_objs: Vec<(u32, u32)>,
    /// Per-function slice `(start, len, orig_frame)` into `frame_objs`, indexed by `FuncId.0`.
    /// `orig_frame` is the prologue frame size at recording time so `concorde-opt` can validate in O(1) that no
    /// frame-compaction pass moved object offsets. Empty on `-O0`/`--fast`.
    pub func_frame_objs: Vec<(u32, u32, u32)>,
    /// Whether `FuncBuilder::new` records stack-frame object boundaries by default (used by tests; `Fx::new` also
    /// enables recording per-function under `-O1+`). `false` on `-O0`/`--fast`.
    pub record_frame_objs: bool,
    /// Per-function Rust attribute hints (`FN_HINT_INLINE*` / `FN_HINT_COLD`), indexed by `FuncId.0`.
    /// Empty on `-O0` / `--fast` (`0` bytes / `0` ns overhead).
    pub fn_hints: Vec<u8>,
    /// Per-function `noalias` parameter bitmasks indexed by `FuncId.0`: bit `r` (`0..16`, GPR `r` of `OP_PARAM`)
    /// marks `&mut T`, `Box<T>`, or freeze `&T` with non-ZST pointee (memory aliasing only; never fold ptr equality).
    /// Empty on `-O0` / `--fast` (`0` bytes / `0` ns overhead).
    pub param_noalias: Vec<u16>,
    /// Per-function `readonly` parameter bitmasks indexed by `FuncId.0`: bit `r` (`0..16`, GPR `r` of `OP_PARAM`)
    /// marks `&T` where `T: Freeze` (`!contains_unsafe_cell(T)`) and non-ZST pointee (immutable across call).
    /// Empty on `-O0` / `--fast` (`0` bytes / `0` ns overhead).
    pub param_readonly: Vec<u16>,
    /// Sparse per-field word-freeze bitmasks `(fid, gpr_r, word_mask)` for `&T` (and single-field struct wrappers
    /// around `&T`, e.g. `TyCtxt<'tcx>`) where `T` is `!Freeze` (e.g. `GlobalCtxt`, `FnCtxt`, `InferCtxt`):
    /// sorted by `(fid, gpr_r)`. Bit `k` (`0..64`) is `1` iff ALL 8 bytes `[8*k .. 8*k+8)` of `*param` lie strictly
    /// inside `Freeze` fields with zero `UnsafeCell`/`UnsafePinned` overlap. Empty on `-O0` / `--fast`.
    pub param_word_freeze: Vec<(u32, u8, u64)>,
    /// Whether some op may carry `FLAG_NONNULL`. `false` on `-O0` / `--fast`.
    pub has_nonnull: bool,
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

/// Shard sizes are estimates, not hard limits. Buffers are CPU-exclusive during IR emission, and
/// function/block/op links are integer indices rather than raw pointers.
#[cold]
fn grow_ir<T: Copy>(buffer: &mut GpuBuffer<T>) {
    let len = buffer.len();
    // Above 1M elements (16 MiB for `Op`), grow by 1.5x instead of 2x to halve per-shard slack on huge worlds
    // while keeping amortized O(1) push cost.
    let next = if len >= (1 << 20) {
        len.saturating_add(len / 2).next_multiple_of(4096).min(u32::MAX as usize)
    } else {
        len.saturating_mul(2).clamp(64, u32::MAX as usize)
    };
    assert!(next > len, "IR exceeds the 32-bit index space");
    buffer.grow_preserving(next).expect("expanding IR storage");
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
            weak_imports: Vec::new(),
            dylibs: Vec::new(),
            import_lib: Default::default(),
            relocs: Vec::new(),
            tlvs: Vec::new(),
            tdata: Vec::new(),
            tdata_relocs: Vec::new(),
            tbss_len: 0,
            personality: None,
            data_items: Vec::new(),
            immut_data_items: Vec::new(),
            pinned_data_items: Vec::new(),
            measured: None,
            names: Vec::new(),
            exports: Vec::new(),
            data_exports: Vec::new(),
            init_array: None,
            link_files: Vec::new(),
            strip_plan: None,
            vtable_method_relocs: Vec::new(),
            virt_called: Vec::new(),
            vtable_method_sigs: Vec::new(),
            virt_call_sites: Vec::new(),
            raw_a64: Vec::new(),
            rodata_items: Vec::new(),
            compact_eh: false,
            native_fns: Vec::new(),
            func_order: Vec::new(),
            frame_objs: Vec::new(),
            func_frame_objs: Vec::new(),
            record_frame_objs: false,
            fn_hints: Vec::new(),
            param_noalias: Vec::new(),
            param_readonly: Vec::new(),
            param_word_freeze: Vec::new(),
            has_nonnull: false,
        })
    }

    /// Notes that the 8 bytes a load, a parameter or a result put into slot `d` are not 0 (`FLAG_NONNULL`): looks at the
    /// ops from `from` on.
    pub fn mark_nonnull(&mut self, from: usize, d: u32) {
        let end = self.n_ops;
        for op in &mut self.ops.as_mut_slice()[from..end] {
            if op.d == d && matches!(op.code, OP_LOAD | OP_PARAM | OP_RETVAL) && matches!(op.ty, TY_PTR | TY_I64) {
                op.flags |= FLAG_NONNULL;
                self.has_nonnull = true;
            }
        }
    }

    /// Removes what only `concorde-opt` reads from the ops in `range`: the marks of `mark_nonnull` (codegen reads the bit
    /// in its own way), and the type `TY_PTR` of additions, for which there are no stencils.
    pub fn clear_nonnull(&mut self, range: std::ops::Range<usize>) {
        for op in &mut self.ops.as_mut_slice()[range] {
            if let Some(plain) = op.step_as_plain() {
                *op = plain;
            }
            if matches!(op.code, OP_LOAD | OP_PARAM | OP_RETVAL) && unpack_cb(op.flags) == 0 {
                op.flags &= !FLAG_NONNULL;
            }
        }
    }

    /// Records Rust attribute hint bits (`FN_HINT_*`) for `fid` (zero allocation when `hints == 0`).
    #[inline]
    pub fn set_fn_hint(&mut self, fid: u32, hints: u8) {
        if hints == 0 {
            return;
        }
        let fi = fid as usize;
        if self.fn_hints.len() <= fi {
            self.fn_hints.resize(fi + 1, 0);
        }
        self.fn_hints[fi] |= hints;
    }

    /// Returns Rust attribute hint bits (`FN_HINT_*`) for `fid` (`0` when unrecorded).
    #[inline]
    pub fn fn_hint(&self, fid: u32) -> u8 {
        self.fn_hints.get(fid as usize).copied().unwrap_or(0)
    }

    /// Records Rust pointer parameter alias/immutability bitmasks (`bit r` = `AbiReg::Gpr(r)`) for `fid`
    /// (zero allocation when both masks are `0`).
    #[inline]
    pub fn set_param_attrs(&mut self, fid: u32, noalias: u16, readonly: u16) {
        let fi = fid as usize;
        if noalias != 0 {
            if self.param_noalias.len() <= fi {
                self.param_noalias.resize(fi + 1, 0);
            }
            self.param_noalias[fi] |= noalias;
        }
        if readonly != 0 {
            if self.param_readonly.len() <= fi {
                self.param_readonly.resize(fi + 1, 0);
            }
            self.param_readonly[fi] |= readonly;
        }
    }

    /// Returns the `noalias` GPR parameter bitmask for `fid` (`0` when unrecorded).
    #[inline]
    pub fn param_noalias_mask(&self, fid: u32) -> u16 {
        self.param_noalias.get(fid as usize).copied().unwrap_or(0)
    }

    /// Returns the `readonly` GPR parameter bitmask for `fid` (`0` when unrecorded).
    #[inline]
    pub fn param_readonly_mask(&self, fid: u32) -> u16 {
        self.param_readonly.get(fid as usize).copied().unwrap_or(0)
    }

    /// Records a sparse per-field 8-byte word-freeze mask (`bit k` = `[8*k..8*k+8)` is strictly `Freeze`) for
    /// `OP_PARAM` `AbiReg::Gpr(reg)` of `fid` (zero-alloc when `word_mask == 0`).
    #[inline]
    pub fn add_param_word_freeze(&mut self, fid: u32, reg: u8, word_mask: u64) {
        if word_mask != 0 && reg < 8 {
            self.param_word_freeze.push((fid, reg, word_mask));
        }
    }

    /// Looks up the sparse per-field word-freeze mask for `(fid, reg)` in a sorted `param_word_freeze` table (`0` if absent).
    #[inline]
    pub fn param_word_freeze_mask(&self, fid: u32, reg: u8) -> u64 {
        self.param_word_freeze
            .binary_search_by_key(&(fid, reg), |&(f, r, _)| (f, r))
            .map_or(0, |i| self.param_word_freeze[i].2)
    }

    /// Records exact stack-frame object boundaries `(off, size)` and final prologue frame size for `fid`.
    pub fn set_func_frame_objs(&mut self, fid: u32, objs: &[(u32, u32)], orig_frame: u32) {
        if objs.is_empty() {
            return;
        }
        let fi = fid as usize;
        if self.func_frame_objs.len() <= fi {
            self.func_frame_objs.resize(fi + 1, (0, 0, 0));
        }
        let start = self.frame_objs.len() as u32;
        self.frame_objs.extend_from_slice(objs);
        self.func_frame_objs[fi] = (start, objs.len() as u32, orig_frame);
    }

    /// Drops the optimized code of `f`, whose ops are now `ops`. They must trap: `f`'s callers rely on what its
    /// optimized code overwrites, which no other code keeps to (see `native_fns`).
    pub fn replace_native_by_trap(&mut self, f: usize, ops: std::ops::Range<usize>) {
        if self.native_fns.get(f).is_none_or(Option::is_none) {
            return;
        }
        debug_assert!(
            !ops.is_empty() && self.ops()[ops].iter().all(|op| op.code == OP_TRAP),
            "optimized function {f} replaced by code that may return: its callers rely on what it overwrote"
        );
        self.native_fns[f] = None;
    }

    /// Returns `true` if any function in this module carries pre-compiled native ARM64 code (`concorde-opt`).
    #[inline]
    pub fn has_native_fns(&self) -> bool {
        self.native_fns.iter().any(Option::is_some)
    }

    #[inline]
    pub fn push(&mut self, op: Op) {
        if self.n_ops >= self.ops.len() {
            grow_ir(&mut self.ops);
        }
        self.bound_words += op_bound(&op) as u64;
        self.ops.as_mut_slice()[self.n_ops] = op;
        self.n_ops += 1;
    }

    /// Reserve a function id; its first op is set by `FuncBuilder`.
    pub fn declare_func(&mut self) -> FuncId {
        if self.n_funcs >= self.func_first_op.len() {
            grow_ir(&mut self.func_first_op);
        }
        self.n_funcs += 1;
        FuncId(self.n_funcs as u32 - 1)
    }

    pub fn new_block(&mut self) -> Block {
        if self.n_blocks >= self.block_first_op.len() {
            grow_ir(&mut self.block_first_op);
        }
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

    /// Lets `imp` be missing at launch (`weak_imports`).
    pub fn weaken_import(&mut self, imp: Import) {
        let name = &self.imports[imp.0 as usize];
        if let Err(at) = self.weak_imports.binary_search(name) {
            self.weak_imports.insert(at, name.clone());
        }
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
        let align = align.max(1);
        while !self.rodata.len().is_multiple_of(align) {
            self.rodata.push(0);
        }
        let off = self.rodata.len() as u32;
        self.rodata.extend_from_slice(bytes);
        let align_log2 = align.trailing_zeros().min(12) as u8;
        self.rodata_items.push((off, bytes.len() as u32, align_log2));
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

    /// Appends raw ARM64 instruction words to `self.raw_a64` for `OP_RAW_A64`, returning `(start_idx, word_count)`.
    pub fn add_raw_a64(&mut self, words: &[u32]) -> (u32, u32) {
        assert!(!words.is_empty() && words.len() <= 64, "OP_RAW_A64 word count must be 1..=64");
        let start = self.raw_a64.len() as u32;
        self.raw_a64.extend_from_slice(words);
        (start, words.len() as u32)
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

/// Returns `op` with its far-call variant when `far_calls` is true and `op` is a near direct call.
#[inline]
pub fn with_far_call(mut op: Op, far_calls: bool) -> Op {
    if far_calls && is_near_call(&op) {
        let sub = op.flags & 7;
        if op.code == OP_TAILCALL && sub >= 4 {
            op.ty = TY_PTR;
        } else {
            op.flags |= 1;
        }
    }
    op
}

/// Whether `op` is a near direct call (`OP_CALL` sub 0, or `OP_TAILCALL` `TY_I64` sub `0 | 2 | 4..=7`).
#[inline]
pub fn is_near_call(op: &Op) -> bool {
    (op.code == OP_CALL && (op.flags & 7) == 0)
        || (op.code == OP_TAILCALL && op.ty == TY_I64 && matches!(op.flags & 7, 0 | 2 | 4..=7))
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
        OP_RAW_A64 => op.b,
        OP_CALL if (op.flags & 7) == 0 => 1,
        OP_TAILCALL if op.ty == TY_I64 => match op.flags & 7 {
            0 => 3,
            2 => 1,
            s @ 4..=7 => (s as u32) - 3 + 3,
            _ => MAX_WORDS[OP_TAILCALL as usize] as u32,
        },
        OP_TLSADDR if (op.flags & 7) <= 2 => 5,
        c => MAX_WORDS[c as usize] as u32,
    };
    base + u32::from(((op.flags >> FLAG_FD_SHIFT) & 7) != 0 && (op.flags & FLAG_REG_ONLY_D) == 0)
}

/// Direct `[sp, #imm]` fast-path kind for `OP_COPYN` (twin of `copyn_fast_kind` in `cg_prelude.metal`):
/// `0` = general `x9`/`x10` copy, `1` = 4B `ldr/str w0` (2w), `2` = 8B `ldr/str x0` (2w),
/// `3` = 16B `ldr/str q0` (2w), `4` = 16B `ldp/stp x0,x1` (2w), `5` = 24B `ldp+ldr; stp+str` (4w),
/// `6` = 32B `ldp/stp q0,q1` (2w), `7` = 1B `ldrb/strb w0` (2w), `8` = 2B `ldrh/strh w0` (2w),
/// `9` = 3B `ldrh+ldrb; strh+strb` (4w), `10` = 12B `ldr x0+ldr w1; str x0+str w1` (4w),
/// `11` = 32B 8B-aligned `ldp/stp x0..x3` (4w).
#[inline]
pub fn copyn_fast_kind(op: &Op) -> u32 {
    if op.code != OP_COPYN || op.a >= 4096 || op.d >= 4096 {
        return 0;
    }
    match op.b {
        1 => 7,
        2 if (op.a & 1) == 0 && (op.d & 1) == 0 => 8,
        3 if (op.a & 1) == 0 && (op.d & 1) == 0 && op.a <= 4092 && op.d <= 4092 => 9,
        4 if (op.a & 3) == 0 && (op.d & 3) == 0 => 1,
        8 if (op.a & 7) == 0 && (op.d & 7) == 0 => 2,
        12 if (op.a & 7) == 0 && (op.d & 7) == 0 && op.a <= 4088 && op.d <= 4088 => 10,
        16 if (op.a & 15) == 0 && (op.d & 15) == 0 => 3,
        16 if (op.a & 7) == 0 && (op.d & 7) == 0 && op.a <= 504 && op.d <= 504 => 4,
        24 if (op.a & 7) == 0 && (op.d & 7) == 0 && op.a <= 504 && op.d <= 504 => 5,
        32 if (op.a & 15) == 0 && (op.d & 15) == 0 && op.a <= 1008 && op.d <= 1008 => 6,
        32 if (op.a & 7) == 0 && (op.d & 7) == 0 && op.a <= 488 && op.d <= 488 => 11,
        _ => 0,
    }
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
    match copyn_fast_kind(op) {
        0 => copy_words(op.b),
        5 | 9 | 10 | 11 => 4,
        _ => 2,
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn module_buf_grows_ops_funcs_and_blocks_geometrically_preserving_data() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 2, funcs: 1, blocks: 1 }).unwrap();
        let mut fids = Vec::new();
        let mut blks = Vec::new();
        for i in 0..200u32 {
            let f = m.declare_func();
            assert_eq!(f.0, i);
            let b = m.new_block();
            assert_eq!(b.0, i);
            m.func_first_op.as_mut_slice()[f.0 as usize] = m.n_ops as u32;
            m.place_block(b);
            m.push(Op { code: OP_CONST, ty: TY_I64, d: i, a: i * 3, b: i * 7, flags: 0 });
            m.push(Op { code: OP_RET, ty: TY_I64, d: 0, a: i, b: 0, flags: 0 });
            fids.push(f);
            blks.push(b);
        }
        assert_eq!(m.n_funcs, 200);
        assert_eq!(m.n_blocks, 200);
        assert_eq!(m.n_ops, 400);
        for i in 0..200u32 {
            assert_eq!(m.func_first_op.as_slice()[fids[i as usize].0 as usize], i * 2);
            assert_eq!(m.block_first_op.as_slice()[blks[i as usize].0 as usize], i * 2);
            let op0 = m.ops()[i as usize * 2];
            assert_eq!((op0.code, op0.d, op0.a, op0.b), (OP_CONST, i, i * 3, i * 7));
        }
    }

    #[test]
    fn op_is_strictly_16b_aligned_uint4_layout() {
        assert_eq!(std::mem::size_of::<Op>(), 16);
        assert_eq!(std::mem::align_of::<Op>(), 16);
        let op = Op { code: OP_ADDI, ty: TY_I64, flags: 0x1234, d: 0xDEAD_BEEF, a: 0xCAFE_BABE, b: 0x0102_0304 };
        let w = op.to_u32x4();
        assert_eq!(Op::from_u32x4(w), op);
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 1, blocks: 1 }).unwrap();
        m.push(op);
        assert_eq!(m.ops().as_ptr() as usize % 16, 0, "ModuleBuf::ops must be 16-byte uint4 aligned");
    }
}
