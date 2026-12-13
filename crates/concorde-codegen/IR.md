# concorde-codegen IR

The IR the frontend (MIR + mono) lowers into and the GPU back end consumes. It is a linear, typed, stack-slot IR:
every value lives in a frame slot, and every op is a pure function of its own 16-byte record. That is what makes
copy-and-patch parallel: op `i` can be sized and emitted knowing nothing about op `i-1`.

Design rules, in order: (1) emission speed, (2) no cross-op state, (3) roughly `rustc -O0` code quality.
There is no register allocator, no instruction selection, no liveness. A few fused ops (`Jmp*` compare-and-branch,
immediate forms) are the only "register-cached fast paths"; see "Fast paths".

## Storage

`ModuleBuf` (`src/ir.rs`) is struct-of-arrays in shared GPU buffers. The frontend writes straight into them.

| buffer           | type  | meaning |
| ---------------- | ----- | ------- |
| `ops`            | `Op`  | all functions' ops back to back; a function is a contiguous run starting at its `Prologue` |
| `func_first_op`  | u32   | per function id: index of its first op |
| `block_first_op` | u32   | per global block id: index of its first op |

Plus CPU-side `rodata`/`data` byte images and `imports` (libSystem symbol names). `entry_func` is the `main`
function (C signature `main(argc, argv) -> int`; dyld calls it through `LC_MAIN` and then `exit`s with the result).

```
#[repr(C)] struct Op { code: u8, ty: u8, flags: u16, d: u32, a: u32, b: u32 }   // 16 bytes
```

`d`, `a`, `b` are slot offsets, immediates, block ids, function ids or import ids, per opcode (table below).
`flags & 7` selects a stencil variant (`sub`): register index of `Param`/`Arg`, source type of conversions,
shift of `PtrIdx`. Block ids, function ids and import ids are global `u32`s the frontend allocates (a scan over
per-function counts gives them in parallel).

A function is `Prologue`, ops, and terminators. A block is a run of ops that ends in `Br`, `Ret*` or `Trap`;
`Jmp*` ops are conditional exits *inside* a block and must be followed (eventually, in the same block) by a
terminator that handles the fall-through. A block is entered only at its first op, which `block_first_op` names.

## Types

`ty` is the type of the value an op operates on (the destination for conversions, the operand for compares):

| ty | name | bytes | notes |
| -- | ---- | ----- | ----- |
| 0 | I8 | 1 | also bool (0/1) |
| 1 | I16 | 2 | |
| 2 | I32 | 4 | |
| 3 | I64 | 8 | |
| 4 | I128 | 16 | two words, low word first |
| 5 | F32 | 4 | |
| 6 | F64 | 8 | |
| 7 | PTR | 8 | alias class of I64 |

Integers are signless; signedness is in the op (`SDiv`, `AShr`, `ICmp*S*`, `SExt`). Aggregates are not values:
they are stack objects (bytes in the frame) moved with `CopyN`/`Memcpy`/`Load`/`Store` of scalar pieces.

## Frame and slots

```
high  +--------------------+  <- x29 (frame pointer, points at the frame record)
      | saved x29, x30     |
      +--------------------+
      | slots / objects    |  addressed [sp, #off], sp fixed for the whole body
      +--------------------+
      | outgoing stack args|  [sp, #0 ..]  (reserved by the builder; see "Calling conventions")
low   +--------------------+  <- sp (16-byte aligned)
```

The `Prologue` op carries the frame size `a` (multiple of 16, < 16 MiB) and emits
`stp x29,x30,[sp,-16]!; mov x29,sp; sub sp,sp,#a`. Its long form (`sub` 1, `FuncBuilder::finish` picks it for a frame
of 16 KiB or more, `PROBE_MIN`) takes the size `a | b << 32` into `x16` (`movz`/`movk`), sets `x17` to the new `sp`,
and moves `sp` down 4 KiB at a time storing a zero at each step (rustc's inline stack probes: a frame larger than
the 16 KiB guard page cannot jump over it, so an overflow faults in the guard and std reports it), then the last
word: frames past 4 GiB too (`huge-stacks`' `[u8; u32::MAX as usize]` local; `FuncBuilder::reserve_huge`). Ret emits `mov sp,x29; ldp x29,x30,[sp],16; ret`, so the
epilogue needs no frame size, and incoming stack arguments are at `[x29, #16 + 8k]` regardless of frame size.
x29 always forms a standard frame chain, so `lldb`/backtraces work and compact-unwind "frame" encoding applies.

A **slot** is a byte offset from `sp`. Slots are ordinary mutable memory (not SSA): the frontend may reuse a
slot for any number of values of any type. Slot access uses the unsigned scaled 12-bit load/store form, which
bounds the offset by access size, and the GPU reports an error naming the op when a value does not fit:

| access | max slot offset |
| ------ | --------------- |
| 1 byte (I8) | < 4096 |
| 2 bytes | < 8192 |
| 4 bytes | < 16384 |
| 8, 16 bytes | < 32768 |

**Far slots** (`far.rs`): a builder that allows them (`FuncBuilder::allow_far`, reserving a 256-byte scratch area in
reach) may hand out slots past these limits; `finish` rewrites each op with such an operand to use a scratch copy
(`FrameAddr` of the far slot into a scratch pointer, `Load`s before the op, `Store`s after), keeping ops that pass
values in registers (`Arg*`, calls, `RetVal*`, `Param*`, `VLd`/`VSt`/`ZLd`/`ZSt`/`Insn`) together with the copies around
the run, and turns a `CopyN` with a side past 4 KiB into `Memcpy`. Lowering uses it only on the retry of a function
whose slots did not fit.

Frontend contract: assign small values (bool, u8) the lowest offsets, then 2-byte, 4-byte, then 8/16-byte values,
and keep big aggregates above (reach them with `FrameAddr`, which reaches 16 MiB in its short form and 4 GiB in its
long form, `sub` 1, which `finish` gives every `FrameAddr` past 16 MiB, and `Load`/`Store`/`Memcpy`
through the pointer, whose own offsets are bounded by the pointee access size only). `FuncBuilder::slot_bytes`
asserts the bound. Slow path if ever needed: a "far" variant of each stencil that forms the address with
`add x16, sp, #hi, lsl 12` first; the measure kernel already computes sizes per op so adding one word is free.

## Calling conventions

**Internal** (calls between IR functions): every argument is one or two 64-bit words in `x0..x7`
(`I128` takes two consecutive registers `xk, xk+1`; floats travel as their bit patterns in integer registers).
The result is in `x0` (`x0,x1` for I128/pairs). Nothing is callee-saved except `sp`/`x29`/`x30`: all values live
in memory between ops, so no stencil keeps anything in registers across a call. `x19..x28` are never touched,
so a C callee's saved registers are preserved. Overflow past 8 words (implemented): the first 8 words travel in `x0..x7`; an argument that does not fit in the registers left, and every later one, goes to the stack in 8-byte words (an `I128` never straddles: it goes whole to the stack and `x7` stays unused). The caller stores them with `ArgStk` at `[sp, #8 * i]` in its reserved outgoing area (`FuncBuilder::new`'s `out_args`, checked by the builder), the callee reads them with `ParamStk` from `[x29, #16 + 8 * i]`. The rule is one function, `builder_ext::arg_places`, used by `FuncBuilder::call*` and `FuncBuilder::params`. Stack words use `x16`/`x17` only, so they may be emitted before or after the register `Arg`s.
Larger aggregates are passed by pointer (caller makes the copy); aggregate returns use a hidden first pointer
argument (sret). Both are frontend lowering decisions, nothing special in the back end.

**C ABI** (calls into libSystem via `CallExt`, and `extern "C"` functions we define): Apple arm64 AAPCS64.
Integers and pointers in `x0..x7`, `f32/f64` in `s0..s7/d0..d7`, results in `x0`/`d0`. Differences from the
internal convention that the IR exposes:
- Narrow integer args are extended to 32 bits by the *caller*: use `Arg` (zero-extend) or `ArgS` (sign-extend).
- Float args use `ArgF` (`s`/`d` register `k`); float results use `RetValF`; float parameters of our own
  `extern "C"` functions use `ParamF`.
- Variadic callees (`printf`, implemented): Apple passes the variadic part on the stack, 8 bytes per argument (16-aligned for `I128`). `FuncBuilder::call_ext_variadic(imp, fixed, var, ret)` puts the fixed integer/pointer arguments in `x0..` and the variadic ones with `ArgStk` at `[sp, #8 * i]`. The frontend applies C's default promotions first (`F32` to `F64`, `I8`/`I16` to `I32`; the builder rejects the unpromoted types). `ArgStk` always stores a whole 8-byte word, so it is also right for named stack arguments of 8 bytes; named narrow stack arguments of a C function are packed by AAPCS64 and are not covered.
- Register indices are explicit in `flags` (`sub`) so a frontend can place a float after integers independently
  (`Arg k=0` and `ArgF k=0` are different registers).
`CallExt` loads the callee from the GOT: `adrp x16, got; ldr x16,[x16,#off]; blr x16`. Imports are bound by dyld
through chained fixups (`LC_DYLD_CHAINED_FIXUPS`), the GOT lives in `__DATA_CONST,__got`.

## Opcodes

`d`, `a`, `b`: s = slot, i = immediate, B = block id, F = function id, I = import id, "-" unused.

| op | ty | d | a | b | meaning |
| -- | -- | - | - | - | ------- |
| `Prologue` | - | - | frame bytes | - | function entry |
| `Const` | I8..I64, F32, F64, PTR | s | imm lo | imm hi | `d = imm64` (float bit pattern); 1-4 move-wide words, `movn` when shorter |
| `Copy` | any | s | s | - | `d = a` |
| `CopyN` | - | s | s | n | frame-to-frame copy of `n` bytes (offsets < 4096, n <= 32 KiB), inline: 32 bytes per `ldp`/`stp` of `q0, q1` (post-indexed), then 8/4/2/1 |
| `Memcpy` | - | s(ptr) | s(ptr) | n | `*d = *a` for `n` bytes through pointers held in slots, inline; larger: call `memcpy` |
| `FrameAddr` | PTR | s | frame off | - | `d = sp + a`; `sub` 1: `a` past 16 MiB (`movz`/`movk`, `add x0, sp, x0`) |
| `GlobalAddr` | PTR | s | data off | - | `flags` 0: address in `__DATA`, 1: in `__TEXT,__const` (rodata); adrp+add; 2: `a` is an import, `d` = the address dyld bound it to (a library's data symbol: adrp+ldr of its GOT entry) |
| `FuncAddr` | PTR | s | F | - | `d = &function` |
| `Load` | any | s | s(ptr) | byte off | `d = *(ty*)(a + b)`; `b` multiple of access size < 4096 * size |
| `Store` | any | s(ptr) | s | byte off | `*(ty*)(d + b) = a` |
| `PtrIdx` | I64 | s | s(ptr) | s(idx) | `d = a + (b << sub)`, `sub` 0..4 |
| `Add Sub Mul And Or Xor` | I8..I128 | s | s | s | wrapping; I128 included |
| `Shl LShr AShr` | I8..I64 | s | s | s | shift amount must be < bit width (frontend inserts the Rust overflow check) |
| `UDiv SDiv URem SRem` | I8..I64 | s | s | s | divisor must be non-zero (frontend checks and panics); I128 via `__udivti3` & co through `CallExt` |
| `AddI SubI` | I8..I64 | s | s | u32 imm | variant chosen from the immediate: < 4096 one instruction, else 32-bit immediate |
| `AndI OrI` | I8..I64 | s | s | imm < 65536 | |
| `ShlI LShrI AShrI` | I8..I64 | s | s | imm < width | |
| `Neg Not` | I8..I128 | s | s | - | |
| `ZExt SExt` | dst I16..I128 | s | s | - | `sub` = source type (narrower than dst) |
| `Trunc` | dst I8..I64 | s | s | - | little-endian, stores the low bytes; `sub` ignored |
| `AddOvfU/S SubOvfU/S MulOvfU/S` | I8..I64 | s | s | s | pair result: value at `d`, flag (I8, 0/1) at `d + size(ty)` |
| `ICmpEq/Ne/Ult/Ule/Slt/Sle` | I8..I128 | s(I8) | s | s | `d = a op b`; `gt`/`ge` by swapping operands |
| `FAdd FSub FMul FDiv` | F32, F64 | s | s | s | |
| `FNeg FSqrt` | F32, F64 | s | s | - | |
| `FCmpEq/Ne/Lt/Le/Gt/Ge` | F32, F64 | s(I8) | s | s | IEEE: unordered is false except `Ne` |
| `SIToFP UIToFP` | dst F32/F64 | s | s | - | `sub` = source int type I8..I64 |
| `FPToSI FPToUI` | dst I8..I64 | s | s | - | saturating, NaN -> 0 (Rust `as`); `sub` 0 = f32, 1 = f64 |
| `FPExt FPTrunc` | F64 / F32 | s | s | - | |
| `Br` | - | - | B | - | terminator |
| `JmpNz JmpZ` | - | - | s(I8) | B | jump if the bool is non-zero / zero; always a long (+-128 MiB) form |
| `JmpEq/Ne/Ult/Ule/Slt/Sle` | I8..I128 | B | s | s | fused compare and jump |
| `Ret` | - | - | - | - | return, no value |
| `RetI` | I8..I128 | - | s | - | return `a` in `x0` (`x0,x1` for I128) |
| `Trap` | - | - | - | - | `brk #1` (abort, unreachable) |
| `Param` / `ParamF` | any / F32,F64 | s | - | - | store incoming `x_sub` / `d_sub` to a slot |
| `Arg` / `ArgS` / `ArgF` | any / I8,I16 / F32,F64 | - | s | - | load `x_sub` (zero-ext) / sign-ext / `d_sub` |
| `Call` | - | - | F | pad | `bl` |
| `CallInd` | - | - | s(ptr) | pad | `blr` |
| `CallExt` | - | - | I | pad | call through the GOT |
| `RetVal` / `RetValF` | any / F32,F64 | s | - | - | store `x0` (`x0,x1`) / `d0` after a call |
| `ArgStk` | any | - | s | byte off | store `a` (zero-extended to 8 bytes; `I128` two words) at `[sp, #b]`, `b` multiple of 8 < 32 KiB |
| `ParamStk` | any | s | byte off | - | load `[x29, #a]` (`a >= 16`, multiple of 8) into slot `d` |
| `ParamAddr` | PTR | s | byte off | - | `d = x29 + a` (`a < 4096`): the incoming stack area's address, a C-variadic definition's `VaList` |
| `TlsAddr` | PTR | s | TLV index | - | `d` = address of thread-local `a` for the calling thread (`adrp`/`add` the descriptor, call its thunk) |
| `AtomicLoad` | I8..I64, PTR, I128 | s | s(ptr) | - | `d = *a`; `sub`: relaxed (plain `ldr`), acquire / acqrel (`ldar`); `I128`: `casp` |
| `AtomicStore` | I8..I64, PTR, I128 | s(ptr) | s | - | `*d = a`; `sub`: relaxed (`str`), release / acqrel (`stlr`); `I128`: `casp` loop |
| `AtomicXchg` | I8..I64, PTR, I128 | s(old) | s(ptr) | s | `d = swap(*a, b)` (`swp`; `I128` `casp` loop) |
| `AtomicCas` | I8..I64, PTR, I128 | s(pair) | s(ptr) | s(2 values) | `cas`: expected at `b`, desired at `b + size` (adjacent); result pair: old value at `d`, success flag (I8) at `d + size`; `I128`: `casp`, needs `b`, `d` < 4096 |
| `FetchAdd FetchSub FetchAnd FetchOr FetchXor FetchSMax FetchSMin FetchUMax FetchUMin FetchNand` | I8..I64, PTR, I128 | s(old) | s(ptr) | s | `d = old; *a = old <op> b` (`ldadd`; sub = negate + `ldadd`; and = `ldclr` of the complement; or/xor/max/min = `ldset`/`ldeor`/`ldsmax`/`ldsmin`/`ldumax`/`ldumin`; nand = `cas` loop); `I128`: `casp` loop |
| `Fence` | - | - | - | - | `dmb ish` (`sub` release/acqrel), `dmb ishld` (acquire), nothing (relaxed, compiler-only) |
| `VLd` | I8..I128, F32, F64 | - | s(ptr) | byte off | SIMD&FP register `v<sub>` (`b/h/s/d/q` by the type's size) = `*(a + b)`; `b` a multiple of the size |
| `VSt` | I8..I128, F32, F64 | s(ptr) | - | byte off | `*(d + b)` = SIMD&FP register `v<sub>` |
| `ZLd` | I128 (z), I8 (p) | - | s(ptr) | byte off < 4096 | SVE register `z<sub>` / `p<sub>` = the bytes at `a + b` (the current vector length's worth) |
| `ZSt` | I128 (z), I8 (p) | s(ptr) | - | byte off < 4096 | the bytes at `d + b` = SVE register `z<sub>` / `p<sub>` |
| `Insn` | - | - | word | - | one raw instruction word (hole kind `K_WORD`) |
| `TailCall` | - | - | F | - | tail call (`become`): `Ret`'s epilogue, then `b` to the function; a terminator, arguments in registers only |
| `TailCallInd` | - | - | s(ptr) | - | the same through a function pointer (`ldr x16` before the epilogue, `br x16`) |

Atomics: `sub` is the memory ordering: `ORD_RELAXED` 0, `ORD_ACQUIRE` 1, `ORD_RELEASE` 2, `ORD_ACQREL` 3 (use 3 for both AcqRel and SeqCst: on arm64 `ldar`/`stlr`/`...al` are sequentially consistent). Orderings invalid for an op (acquire store, release load) have no stencil and are reported as errors. For `AtomicCas` pass the success ordering with acquire added when the failure ordering is Acquire/SeqCst (`cas` has one ordering); weak and strong are the same instruction. Addresses must be naturally aligned (the frontend guarantees it). Builder helpers: `atomic_load`, `atomic_store`, `atomic_rmw`, `atomic_cas`, `fence`.


### Machine instructions

`VLd`, `VSt`, `ZLd`, `ZSt` and `Insn` run instructions the IR has no op for (core_arch's NEON, SVE, CRC32 and crypto
intrinsics, `concorde-lower`'s `llvm.rs`). A frontend loads the operands into registers (`Arg`/`ArgS` for general
registers, `ArgF`, `VLd`, `ZLd`), emits the instruction words with `Insn`, and stores the result (`RetVal`, `RetValF`,
`VSt`, `ZSt`), all in one run with no other op in between: those may use any register as a temporary, these touch
only their own register (and `x9`). The words may use `x0..x15`, `v0..v7` and `v16..v31`, `z0..z7` and
`z16..z31`, and every predicate register; never `v8..v15` (callee-saved in AAPCS64), `x16..x30` or `sp`. Builder:
`vld`, `vst`, `zld`, `zst`, `insn` (`builder_ext.rs`); stencils in `stencil_gen/ops_vec.rs`; `opcheck/vec.rs` runs
every register class and register, and instruction words fed by `VLd` and `Arg`.

The `b` of a call op is its landing pad ("Unwinding"): block id + 1, 0 for none, `LPAD_CATCH` (bit 31) for a catching
one; it changes nothing in the call's code.

Jump-target encoding: `Br`: block in `a`; `JmpNz/JmpZ`: block in `b`; `Jmp<cmp>`: block in `d`.
Branches are always long form (`b.<inverse cond> +8; b target`), so function size is unbounded for branch reach
purposes. `bl` reaches +-128 MiB; a program with more code needs call veneers (error reported, not silent).

Not in the IR on purpose: `Select` (use branches), switches (compare chains; a `JmpTable` stencil is the natural addition: `adr`+`ldr` from a rodata table of block offsets, then `br`), 128-bit shifts and divisions (libcalls).

## Fast paths ("register-cached")

Every op is load-operands, compute, store-result. The fused forms that avoid re-loading or materializing:
`AddI`-family immediates (no constant slot), `Jmp<cmp>` (no bool slot, one compare), `Load`/`Store` with an
immediate offset (no `PtrIdx` for fields), `PtrIdx` with scaled index, `Ret`/`RetI` carrying the epilogue, and the
overflow-checked pair ops (one instruction sequence for value and flag). More are cheap to add: a stencil is a
handful of lines in `src/stencil_gen/`, and variants are selected per op from `ty`, `flags & 7` and, for
immediates, a rule evaluated on the op (`RULE_B12`).

## Executable layout the back end produces

```
__PAGEZERO    4 GiB
__TEXT        file 0, 16 KiB-aligned: header + load commands, __text (all code), __const (rodata), then with a
              personality __unwind_info and __gcc_except_tab (16-aligned after the rodata, in its region)
__DATA_CONST  __got (one chained-fixup bind per import), in whole 16 KiB pages (one chain per page; at least one page);
              the binds name entries of a deduplicated import table (each symbol once, see "Launch reliability")
__DATA        >= 16 KiB: __data (initialized writable statics), __thread_vars, __thread_data, __thread_bss
__LINKEDIT    chained fixups blob, symbol table and strings (see "Symbols"; an empty string table without names), ad-hoc
              code signature (CodeDirectory v0x20400, SHA-256,
              4 KiB pages, linker-signed flag, no requirements)
```

`__DATA` image: `[ data | __thread_vars (24 B per TLV) | __thread_data | __thread_bss ]`, each part 16-aligned (`src/macho_fixups.rs`). The `__DATA` fixup chains (`DYLD_CHAINED_PTR_64`, stride 4, one chain per 16 KiB page, page starts in `starts_in_segment`) hold rebase entries (statics holding pointers) and the TLV thunk binds.

**Statics holding pointers.** `ModuleBuf::add_reloc(at, RelocTarget::{Func(f) | Rodata(off) | Data(off)}, addend)` declares that the 8 bytes at data offset `at` are a pointer (`at` 8-aligned; the bytes already there are ignored). The host sorts the relocations and the TLV binds by offset and builds the chains and page starts (independent of the code size). After layout, `cg_reloc` (CPU twin `cpu/reloc.rs`) writes each rebase entry: `target` (36 bits, the unslid vmaddr; code targets need the per-op offsets, which is why this is a stage of its own) | `next << 51`. dyld slides them (the image is PIE, ASLR is on).

**Thread-locals.** `ModuleBuf::add_tlv(init, size, align)` (align <= 16) returns a TLV index and imports `__tlv_bootstrap`. Pointers in an initial value are `add_tdata_reloc(at, target, addend)` (`at` an offset into `tdata`): rebase entries at `__thread_data + at`, which dyld slides like the data image's before any thread copies the template; the dead-strip takes their targets as roots. Descriptors `{thunk, key, offset}` live in `__thread_vars`, the thunk a chained bind of `__tlv_bootstrap` (dyld replaces it with `tlv_get_addr` because the header carries `MH_HAS_TLV_DESCRIPTORS`); `offset` is relative to the start of `__thread_data`, with `__thread_bss` (section type `S_THREAD_LOCAL_ZEROFILL`) after it for zero-initialized TLVs. `TlsAddr d, index` is `adrp`/`add` of the descriptor (hole source `S_TVAR_A` = data base + `L[LF_TVARS_REL]` + 24 * index; the host writes `LF_TVARS_REL` before the dispatches), then `ldr x16, [x0]; blr x16`, result in `x0` stored to `d`. Builder: `tls_addr`.

Everything that depends on the code size is computed on the GPU (`cg_layout`) and patched into a
position-independent template (`cg_image_patch`, `cg_image_copy`); see `src/macho.rs`.

## Unwinding

A module with a personality (`ModuleBuf::set_personality(f)`: an 8-byte pointer to `f` in the data image with a rebase,
std's `rust_eh_personality` for Rust programs) gets the tables libunwind and the personality read (`src/unwind.rs`):

- **`__unwind_info`**: version 1, no common encodings, one personality (the image offset of that pointer, an image patch
  `LF_DATA_OFF + at`), regular second-level pages of at most 511 entries (absolute function offsets, so no 24-bit limit
  and nothing that depends on the code size), the first-level index with its sentinel at the end of the code, and the
  LSDA index. Every function's encoding is `UNWIND_ARM64_MODE_FRAME` (0x04000000: x29/x30 at x29, nothing else saved);
  one with landing pads adds `UNWIND_HAS_LSDA` and personality 1 (0x54000000) and has its own entry, and a run of
  functions without pads shares one. Functions are the runs of ops from each `Prologue`.
- **LSDAs** (`__gcc_except_tab`, GCC format as std's `find_eh_action` parses it): `lpstart` and the type table omitted,
  call sites in `uleb128` padded to a width that holds any offset of the function (from its size bound, so the length
  is known before layout), then one action record (type index 1: catch) when a pad catches. The call sites partition
  the function from its first call op: a new one starts at each call op whose `b` differs from the previous call op's
  and runs to the next start (the last to the function's end); every call is covered, those without a pad (the
  `_Unwind_Resume` of a pad, say) by an entry with none, so the personality continues unwinding instead of terminating.
  A landing pad is the address of its block's first op, which must store `x0` (the exception: `RetVal`).
- **Layout**: both follow the rodata in its region, so `cg_layout` is unchanged (`ro_pad` grows); section offsets are
  image patches, code offsets are records `{pos, kind | width << 8, x, y}` (`R_ABS`: `u32` = `L[LF_TEXT_OFF]` + 4 *
  `off(x)`; `R_DIFF`: `4 * (off(x) - off(y))` as a `uleb128` of `width` bytes; `off(n_ops)` is the total) that
  `cg_unwind` (twin `unwind::apply`) writes after the emit. The plan's scans run on the pool. rustc keeps the
  personality pointer in `__got` and uses compressed pages; neither matters to libunwind.

Std hello: 59 KB of `__unwind_info`, 82 KB of LSDAs. `tests/unwind.rs` reads the tables back the way libunwind and
the personality do; `cpu_twin.rs`'s `unwind_tables_identical` compares the GPU path with the twin.

## Dead-stripping

The CPU back end leaves out of the written image every function nothing in it refers to, as `ld -dead_strip` does
(`src/strip.rs`, `CpuBackend::dead_strip`; on in the driver, `CONCORDE_STRIP=0` turns it off). Everything is still
compiled: every function is measured and emitted, its words checked like any other's. An op the back end cannot emit in
a left-out function is reported (`CpuTimes::dead_rejects`) but does not stop the image, which does not need it; the
driver stubs that function and reports it like any rejected one, without another back-end run.

- **What is kept:** the entry function, the personality, every function a relocation outside the listed data items
  points at, and, transitively, every function a kept one calls or takes the address of (`Call`, `FuncAddr`) and every
  function a relocation in a data item it addresses (`GlobalAddr`) points at. The frontend lists the data items
  (`ModuleBuf::data_items`; lowering's merge lists those it places: statics, vtables, `Location`s, promoted constants,
  each addressed at its start); without a list, every relocation counts. The data image, the GOT and the TLV templates
  are written whole.
- **Layout:** a left-out function takes no room; the kept functions' ops follow each other as if the others were not
  there. Each function is emitted on its own, its ops' offsets worked out as it is emitted (calls and relocations find a
  function's first word in a table by function id): a kept one into the image, a left-out one into scratch memory at
  the places its ops would have with every function kept, so its branches and the values its holes check are those of
  the full image.
- **What was measured:** where the frontend measured the functions as it wrote them (`ModuleBuf::measured`: lowering's
  merge records every function's words, landing pads and references), the back end reads no op before it emits it:
  the functions' first words come from those words, what the image keeps from those references. It reads the ops of
  the others first (the base's functions, the entry wrapper, a function stubbed after the merge: `Measured::forget`).
  Each op is measured once more where it is emitted, and a function whose words differ from the frontend's fails the
  build (an internal error).
- **Blocks:** a block belongs to the function whose ops contain it. When stripping, an op that names a block of another
  function is rejected ("names a block of another function"); lowering makes none (std hello: none of 91k block
  references leaves its function).
- **Unwind tables:** entries and LSDAs for kept functions only; a function's last call site ends where the next kept
  function starts.
- **The GPU back end** (`CONCORDE_CG=gpu`) writes every function, byte-identical to the twin without stripping (which
  is what `tests/cpu_twin.rs` compares). `tests/strip.rs` checks the rules above and runs every demo stripped and whole.

Std hello (2026-12-12): 10,786 of 62,391 functions kept (509k of 2.47M ops; 2,598 of 9,713 data items reached), text
23.9 -> 4.7 MB, executable 24.7 -> 5.3 MB, the back end 11-12 -> about 6.5 ms per run (docs/SPEED.md, "Dead-stripping"). That is what `main` reaches now that it unwinds and prints backtraces
(lowering's replay finds 10,784 functions); with every data relocation a root, 14,215 functions would be kept, with none,
2,957. A frontend may hand the back end what the image keeps, worked out ahead (`ModuleBuf::strip_plan`, from
`Funcs::reachable`; lowering does, to name only those functions): the back end then takes it instead of walking again.
Whatever rewrites a function after that tells the plan (`Funcs::forget`: the back end measures its words again; what the
image keeps stays as it was, since a stub refers to less).

## Symbols

`ModuleBuf::names` gives function ids their symbols (lowering's are rustc's v0 mangling, `docs/LOWER.md`, "Symbols").
The image gets `LC_SYMTAB` with one local `N_SECT` nlist (section 1, `__text`) per function it keeps that has a name,
in code order (the first id of a function counts), then the string table (`" \0"`, then each name), both after the
chained fixups in `__LINKEDIT`; `LC_DYSYMTAB` lists them all as local. A symbol's `n_value` is `VM_BASE` plus the
function's code offset: the template holds the high half, and a code-offset record of kind `R_SYM` (`unwind.rs`,
written by `cg_unwind` / `unwind::apply` like the unwind tables', but relative to `L[LF_LE_OFF]`) the low half. The
layout reads the bytes of `__LINKEDIT` before the signature from the template (`Image::le_len`, `LayoutParams::le_len`).
std's symbolizer (backtrace-rs) reads exactly this: the defined symbols sorted by address, the last one at or before a
return address names its frame. Without names the image is as before (an empty string table of 16 bytes). `cpu_twin`'s
`symbol_table_identical` checks the GPU path against the twin and what `nm` lists.

## Launch reliability

**Import table.** dyld resolves every entry of the chained-fixup import table at launch (one symbol lookup through
libSystem and its re-exports, about 1 us each), not every GOT slot. `macho_fixups::import_table` lists each
distinct name once; GOT slot `i` (import id `i`, which `CallExt` addresses) binds `ordinal[i]`. Names repeat when
a caller renames imports after lowering: the driver binds every symbol libSystem lacks to `_abort`. Builds from
early December had 2282 such slots out of 2311 (today: 8 of 38 in an M1 program, 30 of 279 in the std hello). 3,000 duplicate entries cost 3.0 ms of
user CPU per launch: 3.7-3.8 ms against 0.72-0.78 ms with the table deduplicated, and 0.7 ms for a rustc no-op
(`cpu_twin::duplicate_import_names_bound_once` builds that module).

**Crashes under load (investigated 2026-12-10).** Executables, ours and rustc's alike, sometimes died at start-up
with SIGSEGV, SIGBUS or SIGABRT (SIGILL/SIGTRAP when the stray `pc` happens to be mapped), and their own signal
handlers never ran. The cause is not in the Mach-O. The ErisMacShell daemon (root; `apps/ErisMacShell`, injector
in `libs/ErisMacInjectLib`) injects its payload into every process that looks like an AppKit app, and Command Line
Tools' Python is one (`com.apple.python3`, `Python.app`); other framework Pythons are `org.python.python`.
`subprocess.run` forks a `Python.app` child, which then execs the program. The daemon maps the payload into the
child (`inject::load`), then starts a separate helper process (`eris-inject-thread`) that calls `task_for_pid`
again and `thread_create_running` at the payload's entry, with the stack it allocated. When the exec happens in
between, that thread starts in the new image at an address that is no longer mapped, with every register zero but
`pc` and `sp` (`sp` ends in `0xff00`: the helper's stack top). Its fault kills the process, and no handler can run
because `sp` is invalid as well. If libSystem's initializer runs first, `_objc_init` sees the extra thread and calls
`_objc_fatal` (SIGABRT). The daemon logs `loading into com.apple.python3 (pid N) failed: starting the thread
failed: eris-inject-thread: read thread state: (ipc/send) invalid destination port` in
`/Library/Logs/erismacshell.log` for each crashed pid. Launches that never create a `Python.app` process never
crashed: shell loops, a C `posix_spawn` loop, a C `fork`/`execve` loop, Rust's `Command`.

Our binaries crashed more often only because they lived longer in dyld: the thread has to land while the new image
is alive. Measured with Python's `subprocess.run(capture_output=True)`, the binaries interleaved, 20 minutes,
14,914 launches each, on a busy machine (8 `yes` loops, other agents, memory pressure level 2); crashes are
SIGSEGV + SIGBUS + SIGABRT + SIGTRAP, SIGKILLs (3, unexplained) left out:

| executables | import table | crashes | rate |
|---|---|---|---|
| ours, before: the 3,000-duplicate test module, a `no_std` no-op and an M1-style program built at 17:30 | 2,311-3,001 entries | 73 of 44,742 | 0.163% |
| ours, after: the same three built with the fix | 2-33 entries | 26 of 44,742 | 0.058% |
| rustc/ld64 builds of the no-op and the M1-style program | | 17 of 29,828 | 0.057% |

Before against after: p = 1e-6 (one-sided binomial on the 99 crashes); the test module alone, where only the table
differs: 23 against 11 (p = 0.03); after against rustc: no difference. (The other two "before" builds also predate
today's lowering, which leaves far fewer symbols unresolved.) Other launchers, same day: 41,500 `posix_spawn` launches (34,000 of ours, many with 2311 entries), 3,000 C
`fork`/`execve`, 4,000 from zsh and bash: no crash. A second Python run (7 minutes) launched each program both
ways in turn: with the default fork, 24, 24 and 4 crashes in 8,523 launches (the 2311- and 3001-entry builds, a
rustc no-op); with `close_fds=False`, which makes `subprocess` use `posix_spawn`, none in 3 x 8,523.

How it was found, without a debugger: a launcher that registers itself as the child's exception handler
(`posix_spawnattr_setexceptionports_np`, or `task_set_exception_ports` on itself, which children inherit across
fork and exec) and logs per crash the registers, `far`/`esr`, the region map (`mach_vm_region` +
`proc_regionfilename`), every thread's `pc`/`sp` and the code bytes against the file; and a `preexec_fn` in the
forked Python child that waits 30 ms before exec and dumps any thread other than its own with the strings of the
region it runs in (they named `liberismacshell.dylib`). `~/Library/Logs/DiagnosticReports` had no reports for
these crashes: ReportCrash wrote nothing on this machine after 04:42 that day.

Consequences: any Python harness (`run_m1.py`, the agents' scripts) can see a signal from any process it starts,
`rustc` and `concorde` included. The fix belongs in the injector: suspend the task and check that the payload is
still mapped at the thread's `pc` before `thread_create_running`, or skip `Python.app`. A harness can avoid it by
spawning with `posix_spawn` (`subprocess.run(..., close_fds=False)` takes that path on macOS), which never creates
a `Python.app` child.

**Header audit against ld64** (std hello, both linkers): segments 16 KiB-aligned in file and memory, protections
equal (`__TEXT` r-x, `__DATA_CONST` rw with `SG_READ_ONLY`, `__DATA` rw, `__LINKEDIT` r), no segment's file size
past the end of the file, `vmsize == filesize` for the data segments (no zero fill), chained fixups parse
(`dyld_info -fixups`), chains end at page boundaries, every 4 KiB page up to the signature hashed and verified
(`codesign --verify`), CodeDirectory fields the same as ld64's linker signature (v0x20400, flags adhoc|linker-signed,
SHA-256, exec segment flags `MAIN_BINARY`; ld64 puts the `__text` size in `execSegLimit`, we put the `__TEXT` size),
`LC_MAIN` stack size 0 (default 8 MiB), entry 4-aligned, the file written with `write` by the CPU back end (no
mmap in the driver's path, nothing written after hashing). Still different from ld64 and not involved: one fixed
`LC_UUID` for every executable (`ConcordeCodegen0`), no `LC_SOURCE_VERSION`, `LC_FUNCTION_STARTS`,
`LC_DATA_IN_CODE` or export trie, and `minos`/`sdk` 14.0.

## What the full language still needs

- **Unwinding, statics with pointers, thread-locals, atomics, variadic C calls, argument overflow**: done, see above.
- **Aggregate ABI.** Lowering, not codegen: Rust ABI is ours (internal convention, by-pointer/sret for > 2 words);
  `extern "C"` structs follow AAPCS64 (HFA in `d` registers, <= 16 bytes in `x` pairs, larger by reference), which
  only needs more `Arg`/`ParamF` placement by the frontend.
- **Large frames.** Probing (the prologue's long form) and far slot addressing: done, above.
- **128-bit division/shifts, `memcpy` > 32 KiB, jump tables**: stencils or libcalls as listed above.
- **Known limits of the new pieces:** TLV alignment above 16; `I128` `AtomicCas` needs its slots below 4 KiB; `I128` atomic load/store use `casp` (a write, so not for read-only memory); named narrow stack arguments of C calls.

## Back end in one page

Stencils (`src/stencil_gen/`, run by `build.rs`): one machine-code template per (opcode, type, variant), about 700 of them, about 3300 instructions, written with a small ARM64 assembler that records each instruction's text. They are
hand-assembled, not clang-compiled, on purpose: Mach-O arm64 has no absolute-immediate relocation (a C extern "hole"
becomes an `adrp`+GOT load, i.e. an extra memory access per immediate), the slot-per-value design makes the code
trivial (load, op, store), and exact hole positions come from construction instead of parsing an object file. The
unit test assembles every recorded instruction with `clang` and compares words (3292 instructions, 0 mismatches);
`src/opcheck/` then executes 45k self-checks (every op family including every atomic op, type and ordering, edge values, expected results from Rust) in a
generated executable. Output of the generator is one 30 KB blob (`stencils.bin`) uploaded to a GPU buffer.

The CPU twin (`src/cpu/`, `CpuBackend`) runs the same stages in Rust on `concorde-cpu`'s utility-QoS pool and writes byte-identical files (the image template on a thread of its own beside the measure pass and the emit: the
template gives its `Shape`, what the layout needs before `__LINKEDIT`, ahead of its symbols, and the code is emitted
against `link::early_layout` while the symbols are made; the whole layout must then agree in the fields the emit read,
`link::EMIT_FIELDS`). Std hello (2.39M ops, 2026-12-12): the twin 7-8 ms, the GPU path 8.6 ms warm (2.2 ms of GPU time) plus about 16 ms the first time a process binds the driver's large module buffers; docs/SPEED.md, "Code generation, measured". It is the Rule 0 oracle for the kernels, the fallback in the boot window, and faster than the GPU path for everything measured (warm, one process, whole `compile` call: hello 0.1 vs 1.2 ms, tree5k (87k ops) 0.4 vs 1.3 ms, opcheck (543k ops) 1.8 vs 3.0 ms, tree50k (867k ops) 2.6 vs 3.3 ms). Page hashing uses the ARMv8 SHA-2 instructions. Tests: `tests/cpu_twin.rs` (demos, opcheck, the 50k-function module, random IR from `src/randir.rs` including error cases). Any kernel change needs the matching change in `src/cpu/` first.

GPU stages, all in one command buffer, one wait (`src/compile/`, kernels in `shaders/`):
`cg_measure` (words per op) -> concorde-gpu `encode_scan_u32_total` (offsets and total) -> `cg_layout` (one thread: file
layout from the total) -> `cg_image_patch` + `cg_image_copy` (headers, chained fixups, CodeDirectory header, GOT,
rodata, data copied into the output) -> `cg_emit` (stencil copy + hole patching, one thread per op) -> `cg_reloc` (rebase entries, one thread per relocation, skipped when there are none) -> `cg_unwind` (the unwind tables'
code offsets, one thread per record, skipped without a personality) -> `cg_sha_pages` (one thread per 4 KiB page; hashes written into the CodeDirectory). The output file is mmapped
(`create_output_file`) and wrapped as the GPU buffer; its size is a worst-case bound from the per-opcode maxima
tracked while the IR is pushed, trimmed after completion. Errors (no stencil, value does not fit a field, an op that
names a block or function past its table or whose first op is past the ops) are reported through a status buffer with
the op index and the file is deleted; no kernel reads a table at an id it has not checked (`cg_emit`'s third status word;
`cg_layout` and `cg_reloc` read nothing for a bad entry function or static, which `macho::check_ids` reports first, on
the host, for both back ends). The twin fails the same way where the GPU path does (`cpu_twin`'s
`bad_ids_fail_cleanly`), never with a panic; a landing pad naming a block that does not exist fails the image
(`unwind::Plan::bad_pad`).

Hole kinds (`src/opcodes.rs`): scaled load/store offset, add/sub immediate (low/high 12 bits), move-wide chunks,
`b`/`bl` 26-bit, `adrp`, page offset, a whole word (`Insn`). Sources: `d`, `a`, `b`, `imm64`, block/function address, data/rodata/GOT
address (all derived from the GPU-computed layout).
