//! Convenience builder a frontend (or a test) uses to emit ops of one function. Slots are bump-allocated with
//! natural alignment, keeping narrow slots below the unscaled-offset limits (see `IR.md`, "Frame").

use crate::builder_ext::{Place, arg_places};
use crate::ir::*;
use crate::opcodes::*;

pub struct FuncBuilder<'m> {
    pub m: &'m mut ModuleBuf,
    pub id: FuncId,
    frame: u32,
    prologue: usize,
    out_args: u32,
    /// A pool low in the frame for narrow slots and overflow pairs (`reserve_small`): `(next, end)`.
    small: (u32, u32),
    /// The landing pad `call` and `call_ind` give their op (`Op::b`: block + 1, `LPAD_CATCH`; 0 for none).
    pub unwind: u32,
    /// Slots out of direct reach are allowed (`allow_far`): the scratch area, whether any was handed out, and the
    /// function's first block.
    far: Option<(u32, bool)>,
    first_block: usize,
    /// When set (`track_blocks`), every block placed and the op it starts at, in placement order (a coroutine body's
    /// analysis rebuilds its control flow from them).
    pub placed: Option<Vec<(Block, usize)>>,
    /// The end of an area above every slot for objects past 4 GiB of frame (`reserve_huge`), if any.
    huge_end: u64,
    /// Recorded per-object frame allocations `(off, size)` when `record_objs` is true (empty on `-O0`/`--fast`).
    frame_objs: Vec<(u32, u32)>,
    record_objs: bool,
}

/// The frame size from which the prologue probes the stack (the guard page's: 16 KiB).
pub const PROBE_MIN: u64 = 16 << 10;

fn tysize(ty: u8) -> u32 {
    1 << TY_LOG2[ty as usize]
}

impl<'m> FuncBuilder<'m> {
    /// Start function `id`; `out_args` bytes at the bottom of the frame are reserved for stack-passed call args.
    pub fn new(m: &'m mut ModuleBuf, id: FuncId, out_args: u32) -> Self {
        let prologue = m.n_ops;
        let m_blocks = m.n_blocks;
        let record_objs = m.record_frame_objs;
        m.func_first_op.as_mut_slice()[id.0 as usize] = prologue as u32;
        m.push(Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a: 0, b: 0 });
        FuncBuilder {
            m,
            id,
            frame: (out_args + 15) & !15,
            prologue,
            out_args: (out_args + 15) & !15,
            small: (0, 0),
            unwind: 0,
            far: None,
            first_block: m_blocks,
            placed: None,
            huge_end: 0,
            frame_objs: Vec::new(),
            record_objs,
        }
    }

    /// Enables exact stack-frame object boundary recording for this function (used under `-O1+`).
    #[inline]
    pub fn enable_frame_objs(&mut self) {
        self.record_objs = true;
    }

    /// Returns whether this builder is recording stack-frame object boundaries.
    #[inline]
    pub fn is_recording_frame_objs(&self) -> bool {
        self.record_objs
    }

    /// Disables and clears recorded stack-frame object boundaries (used when frame layout is rewritten, e.g.
    /// coroutine/colouring frames or `>= 16 MiB` huge frames).
    #[inline]
    pub fn discard_frame_objs(&mut self) {
        self.record_objs = false;
        self.frame_objs.clear();
    }

    /// Records an individual stack-frame object `[off, off + size)` when recording is enabled.
    #[inline]
    pub fn push_frame_obj(&mut self, off: u32, size: u32) {
        if self.record_objs && size > 0 {
            self.frame_objs.push((off, size));
        }
    }

    /// Returns the slice of all recorded stack-frame objects `(off, size)` (`slot`, `slot_bytes`, `pair_slot`,
    /// and `push_frame_obj`) accumulated so far for this function.
    #[inline]
    pub fn recorded_frame_objs(&self) -> &[(u32, u32)] {
        &self.frame_objs
    }

    /// Reserves `size` bytes aligned to `align` above every slot taken so far (none may be taken after it): the
    /// offset of the area, which may make the frame larger than 4 GiB. Its addresses are `FrameAddr`s of offsets
    /// below 4 GiB.
    pub fn reserve_huge(&mut self, size: u64, align: u32) -> u64 {
        let base = (self.frame as u64).next_multiple_of(align.max(16) as u64);
        self.huge_end = base + size;
        base
    }

    /// Lets slots fall out of direct reach (a function with more than 4 KiB of narrow slots, or 32 KiB of words):
    /// `finish` then rewrites the ops that use them through a scratch area reserved now, low in the frame
    /// (`far::legalize`).
    pub fn allow_far(&mut self) {
        let s = self.slot_bytes_untracked(crate::far::SCRATCH, 16);
        self.far = Some((s, false));
    }

    /// Global block index of the first block belonging to this function.
    pub fn first_block(&self) -> usize {
        self.first_block
    }

    /// Whether any slot or emitted op operand in this function exceeded direct reach and requires `far::legalize`.
    pub fn needs_far(&self) -> bool {
        self.far.is_some_and(|f| f.1)
            || (self.frame > 4096
                && crate::far::has_far_op(&self.m.ops.as_slice()[self.prologue + 1..self.m.n_ops]))
    }

    /// Reserves `n` bytes now (low in the frame) from which later 1-, 2- and 4-byte slots and overflow pairs are
    /// taken, so they stay within direct reach in a function with more than 4 KiB (16 KiB for words) of other slots.
    pub fn reserve_small(&mut self, n: u32) {
        let base = self.slot_bytes_untracked(n.max(32), 16);
        self.small = (base, base + n.max(32));
    }

    fn take_small(&mut self, size: u32, align: u32) -> Option<Slot> {
        let off = (self.small.0 + align - 1) & !(align - 1);
        if off + size <= self.small.1 {
            self.small.0 = off + size;
            Some(off)
        } else {
            None
        }
    }

    /// Allocate a slot for a value of type `ty`.
    pub fn slot(&mut self, ty: u8) -> Slot {
        self.slot_bytes(tysize(ty), tysize(ty))
    }

    /// Allocates `size` bytes with `align` WITHOUT recording a frame-object boundary (used for container regions
    /// such as `allow_far`, `reserve_small`, and `Base::Far` whose individual sub-objects are recorded separately).
    pub fn slot_bytes_untracked(&mut self, size: u32, align: u32) -> Slot {
        if size <= 4
            && let Some(o) = self.take_small(size, align)
        {
            return o;
        }
        let off = (self.frame + align - 1) & !(align - 1);
        self.frame = off + size;
        // Unsigned scaled immediates limit direct slot access: bytes < 4 KiB, halves < 8 KiB, words < 16 KiB, else 32 KiB.
        let reach = match size {
            1 => 4096,
            2 => 8192,
            4 => 16384,
            _ => 32768,
        };
        if size <= 16 && off + size > reach {
            match &mut self.far {
                Some(f) => f.1 = true,
                None => panic!("frame slot out of direct reach ({off}+{size} > {reach}); see IR.md"),
            }
        }
        off
    }

    /// Allocate `size` bytes with `align` (a stack object, or a pair like `(value, overflow flag)`).
    pub fn slot_bytes(&mut self, size: u32, align: u32) -> Slot {
        let off = self.slot_bytes_untracked(size, align);
        if self.record_objs && size > 0 {
            self.frame_objs.push((off, size));
        }
        off
    }

    /// Slot for an overflow-checked result pair `(value: ty, flag: u8)`; the flag lives at `slot + size(ty)`.
    pub fn pair_slot(&mut self, ty: u8) -> Slot {
        match self.take_small(tysize(ty) + 1, tysize(ty)) {
            Some(o) => {
                if self.record_objs {
                    self.frame_objs.push((o, tysize(ty) + 1));
                }
                o
            }
            None => {
                let o = self.slot_bytes(tysize(ty) + 1, tysize(ty));
                // The flag is read as a byte: it has the byte reach.
                let end = o + tysize(ty) + 1;
                if end > 4096 {
                    match &mut self.far {
                        Some(f) => f.1 = true,
                        None => panic!("frame slot out of direct reach (pair flag at {end} > 4096); see IR.md"),
                    }
                }
                o
            }
        }
    }

    pub fn op(&mut self, code: u8, ty: u8, flags: u16, d: u32, a: u32, b: u32) {
        self.m.push(Op { code, ty, flags, d, a, b });
    }

    /// Emit a table-backed sequence of 1..=64 raw ARM64 instruction words via `OP_RAW_A64`.
    pub fn raw_a64(&mut self, words: &[u32]) {
        let (start, len) = self.m.add_raw_a64(words);
        self.op(OP_RAW_A64, TY_I8, 0, 0, start, len);
    }

    pub fn new_block(&mut self) -> Block {
        self.m.new_block()
    }

    pub fn place(&mut self, b: Block) {
        self.m.place_block(b);
        if let Some(p) = self.placed.as_mut() {
            p.push((b, self.m.n_ops));
        }
    }

    /// Start a fresh block right here.
    pub fn block(&mut self) -> Block {
        let b = self.m.new_block();
        self.place(b);
        b
    }

    /// The op index of the function's `Prologue`.
    pub fn first_op(&self) -> usize {
        self.prologue
    }

    pub fn konst(&mut self, ty: u8, d: Slot, v: u64) {
        self.op(OP_CONST, ty, 0, d, v as u32, (v >> 32) as u32);
    }

    pub fn konst_new(&mut self, ty: u8, v: u64) -> Slot {
        let d = self.slot(ty);
        self.konst(ty, d, v);
        d
    }

    pub fn copy(&mut self, ty: u8, d: Slot, a: Slot) {
        self.op(OP_COPY, ty, 0, d, a, 0);
    }

    /// `d = a <code> b` for the plain three-slot ops (arithmetic, compares, float ops).
    pub fn bin(&mut self, code: u8, ty: u8, d: Slot, a: Slot, b: Slot) {
        self.op(code, ty, 0, d, a, b);
    }

    pub fn bin_new(&mut self, code: u8, ty: u8, a: Slot, b: Slot) -> Slot {
        let d = self.slot(ty);
        self.bin(code, ty, d, a, b);
        d
    }

    /// Compare producing a bool (i8) in a new slot.
    pub fn cmp_new(&mut self, code: u8, ty: u8, a: Slot, b: Slot) -> Slot {
        let d = self.slot(TY_I8);
        self.op(code, ty, 0, d, a, b);
        d
    }

    pub fn imm(&mut self, code: u8, ty: u8, d: Slot, a: Slot, imm: u32) {
        self.op(code, ty, 0, d, a, imm);
    }

    pub fn load(&mut self, ty: u8, d: Slot, ptr: Slot, off: u32) {
        self.op(OP_LOAD, ty, 0, d, ptr, off);
    }

    pub fn store(&mut self, ty: u8, ptr: Slot, val: Slot, off: u32) {
        self.op(OP_STORE, ty, 0, ptr, val, off);
    }

    pub fn frame_addr(&mut self, d: Slot, off: u32) {
        self.op(OP_FRAMEADDR, TY_PTR, 0, d, off, 0);
    }

    /// `d = x29 + off`: the caller's outgoing stack area from `off = 16` (`ParamAddr`).
    pub fn param_addr(&mut self, d: Slot, off: u32) {
        self.op(OP_PARAMADDR, TY_PTR, 0, d, off, 0);
    }

    pub fn global_addr(&mut self, d: Slot, rodata: bool, off: u32) {
        self.op(OP_GLOBALADDR, TY_PTR, rodata as u16, d, off, 0);
    }

    /// `d` = the address import `imp` is bound to (an extern static of a library: its GOT entry's value).
    pub fn got_addr(&mut self, d: Slot, imp: Import) {
        self.op(OP_GLOBALADDR, TY_PTR, 2, d, imp.0, 0);
    }

    pub fn func_addr(&mut self, d: Slot, f: FuncId) {
        self.op(OP_FUNCADDR, TY_PTR, 0, d, f.0, 0);
    }

    pub fn br(&mut self, b: Block) {
        self.op(OP_BR, TY_I8, 0, 0, b.0, 0);
    }

    /// Jump to `target` if bool slot `cond` is non-zero.
    pub fn jmp_nz(&mut self, cond: Slot, target: Block) {
        self.op(OP_JMPNZ, TY_I8, 0, 0, cond, target.0);
    }

    pub fn jmp_z(&mut self, cond: Slot, target: Block) {
        self.op(OP_JMPZ, TY_I8, 0, 0, cond, target.0);
    }

    /// Fused compare-and-jump (`code` is one of `OP_JMP_*`).
    pub fn jmp_cmp(&mut self, code: u8, ty: u8, a: Slot, b: Slot, target: Block) {
        self.op(code, ty, 0, target.0, a, b);
    }

    pub fn ret(&mut self) {
        self.op(OP_RET, TY_I8, 0, 0, 0, 0);
    }

    pub fn ret_val(&mut self, ty: u8, a: Slot) {
        self.op(OP_RETI, ty, 0, 0, a, 0);
    }

    pub fn trap(&mut self) {
        self.op(OP_TRAP, TY_I8, 0, 0, 0, 0);
    }

    /// Receive parameter register `k` (internal convention) into a new slot. Splits `TY_I128` into two clean 8-byte
    /// `TY_I64` ops (`k` -> `d`, `k + 1` -> `d + 8`) so 16-byte struct/slice-pair fields stay single-width.
    pub fn param(&mut self, ty: u8, k: u8) -> Slot {
        let d = self.slot(ty);
        if ty == TY_I128 {
            self.op(OP_PARAM, TY_I64, k as u16, d, 0, 0);
            self.op(OP_PARAM, TY_I64, (k + 1) as u16, d + 8, 0, 0);
        } else {
            self.op(OP_PARAM, ty, k as u16, d, 0, 0);
        }
        d
    }

    /// Place call arguments: registers for the first 8 words (`OP_ARG`), then the outgoing stack area (`OP_ARGSTK`).
    /// Splits `TY_I128` into two clean 8-byte `TY_I64` ops so 16-byte struct/slice-pair fields stay single-width.
    /// See `arg_places` for the assignment rule.
    fn args(&mut self, args: &[(u8, Slot)]) {
        let tys: Vec<u8> = args.iter().map(|a| a.0).collect();
        let (places, stack) = arg_places(&tys);
        assert!(stack <= self.out_args, "call needs {stack} B of outgoing stack arguments, {} reserved", self.out_args);
        for (&(ty, s), pl) in args.iter().zip(places) {
            match pl {
                Place::Reg(k) => {
                    if ty == TY_I128 {
                        self.op(OP_ARG, TY_I64, k as u16, 0, s, 0);
                        self.op(OP_ARG, TY_I64, (k + 1) as u16, 0, s + 8, 0);
                    } else {
                        self.op(OP_ARG, ty, k as u16, 0, s, 0);
                    }
                }
                Place::Stack(off) => {
                    if ty == TY_I128 {
                        self.op(OP_ARGSTK, TY_I64, 0, 0, s, off);
                        self.op(OP_ARGSTK, TY_I64, 0, 0, s + 8, off + 8);
                    } else {
                        self.op(OP_ARGSTK, ty, 0, 0, s, off);
                    }
                }
            }
        }
    }

    /// Receive all parameters of the internal convention (see `arg_places`) into new slots. Splits `TY_I128` into two
    /// clean 8-byte `TY_I64` ops so 16-byte struct/slice-pair fields stay single-width.
    pub fn params(&mut self, tys: &[u8]) -> Vec<Slot> {
        let (places, _) = arg_places(tys);
        let mut slots: Vec<Slot> = tys.iter().map(|&t| self.slot(t)).collect();
        // Registers first (x0..x7 are live until saved); stack words use x16/x17 only.
        for (i, (&ty, pl)) in tys.iter().zip(&places).enumerate() {
            if let Place::Reg(k) = *pl {
                if ty == TY_I128 {
                    self.op(OP_PARAM, TY_I64, k as u16, slots[i], 0, 0);
                    self.op(OP_PARAM, TY_I64, (k + 1) as u16, slots[i] + 8, 0, 0);
                } else {
                    self.op(OP_PARAM, ty, k as u16, slots[i], 0, 0);
                }
            }
        }
        for (i, (&ty, pl)) in tys.iter().zip(&places).enumerate() {
            if let Place::Stack(off) = *pl {
                if ty == TY_I128 {
                    self.op(OP_PARAMSTK, TY_I64, 0, slots[i], 16 + off, 0);
                    self.op(OP_PARAMSTK, TY_I64, 0, slots[i] + 8, 24 + off, 0);
                } else {
                    self.op(OP_PARAMSTK, ty, 0, slots[i], 16 + off, 0);
                }
            }
        }
        std::mem::take(&mut slots)
    }

    /// C call of a variadic function (Apple arm64: the variadic part goes on the stack, 8 bytes per argument,
    /// 16-aligned for I128). `fixed` are integer/pointer arguments in x0..; floats in `var` must already be F64 and
    /// narrow integers widened to I32 by the frontend (C default promotions).
    pub fn call_ext_variadic(
        &mut self,
        imp: Import,
        fixed: &[(u8, Slot)],
        var: &[(u8, Slot)],
        ret: Option<u8>,
    ) -> Option<Slot> {
        assert!(fixed.len() <= 8 && fixed.iter().all(|a| !matches!(a.0, TY_I128 | TY_F32 | TY_F64)));
        let mut off = 0u32;
        for &(ty, s) in var {
            assert!(ty != TY_F32 && ty != TY_I8 && ty != TY_I16, "promote variadic float/narrow arguments first");
            if ty == TY_I128 {
                off = (off + 15) & !15;
            }
            assert!(
                off + tysize(ty).max(8) <= self.out_args,
                "variadic call needs more than the {} B reserved",
                self.out_args
            );
            self.op(OP_ARGSTK, ty, 0, 0, s, off);
            off += tysize(ty).max(8);
        }
        for (k, &(ty, s)) in fixed.iter().enumerate() {
            self.op(OP_ARG, ty, k as u16, 0, s, 0);
        }
        self.op(OP_CALLEXT, TY_I64, 0, 0, imp.0, 0);
        self.result_slot(ret)
    }

    /// The result of the call just made (`x0`, `x0:x1` split into two clean 8-byte `TY_I64` `OP_RETVAL`s for `I128`),
    /// if any, in a new slot.
    fn result_slot(&mut self, ret: Option<u8>) -> Option<Slot> {
        ret.map(|ty| {
            let d = self.slot(ty);
            if ty == TY_I128 {
                self.op(OP_RETVAL, TY_I64, 0, d, 0, 0);
                self.op(OP_RETVAL, TY_I64, 1, d + 8, 0, 0);
            } else {
                self.op(OP_RETVAL, ty, 0, d, 0, 0);
            }
            d
        })
    }

    /// Internal-convention call: args in x0.., result (if any) from x0 into a new slot.
    pub fn call(&mut self, f: FuncId, args: &[(u8, Slot)], ret: Option<u8>) -> Option<Slot> {
        self.args(args);
        self.op(OP_CALL, TY_I64, 0, 0, f.0, self.unwind);
        self.result_slot(ret)
    }

    /// C-ABI call into an imported function (integer/pointer args only here; narrow ints sign-extended if `s`).
    pub fn call_ext(&mut self, imp: Import, args: &[(u8, Slot)], ret: Option<u8>) -> Option<Slot> {
        self.args(args);
        self.op(OP_CALLEXT, TY_I64, 0, 0, imp.0, 0);
        self.result_slot(ret)
    }

    pub fn call_ind(&mut self, fptr: Slot, args: &[(u8, Slot)], ret: Option<u8>) -> Option<Slot> {
        self.args(args);
        self.op(OP_CALLIND, TY_I64, 0, 0, fptr, self.unwind);
        self.result_slot(ret)
    }

    /// Tail call (`become`): args in x0.. (registers only: stack arguments live in this frame), then the epilogue and a
    /// jump to `f`, which returns to this function's caller. Ends the block.
    pub fn tail_call(&mut self, f: FuncId, args: &[(u8, Slot)]) {
        self.args(args);
        self.op(OP_TAILCALL, TY_I64, 0, 0, f.0, 0);
    }

    pub fn tail_call_ind(&mut self, fptr: Slot, args: &[(u8, Slot)]) {
        self.args(args);
        self.op(OP_TAILCALLIND, TY_I64, 0, 0, fptr, 0);
    }

    /// Finish the function: make far slot accesses direct (`allow_far`), patch the prologue with the final frame size.
    pub fn finish(self) {
        let did_far = self.needs_far();
        if did_far {
            match self.far {
                Some((scratch, _)) => {
                    if let Err(e) = crate::far::legalize(self.m, self.prologue, self.first_block, scratch) {
                        panic!("{e}");
                    }
                }
                None => panic!("frame slot out of direct reach (op operand exceeds direct reach); see IR.md"),
            }
        }
        let size = ((self.frame as u64).max(self.huge_end) + 15) & !15;
        // A frame of 16 MiB or more: the frame addresses' long forms; of 16 KiB or more, the prologue's, which probes
        // the stack (`IR.md`, "Frame and slots").
        if size >= 1 << 24 {
            let end = self.m.n_ops;
            for op in &mut self.m.ops.as_mut_slice()[self.prologue + 1..end] {
                if op.code == OP_FRAMEADDR && op.a >= 1 << 24 {
                    op.flags = 1;
                }
            }
        }
        if size >= PROBE_MIN {
            let p = &mut self.m.ops.as_mut_slice()[self.prologue];
            (p.flags, p.a, p.b) = (1, size as u32, (size >> 32) as u32);
        } else {
            self.m.ops.as_mut_slice()[self.prologue].a = size as u32;
        }
        if self.record_objs && !did_far && !self.frame_objs.is_empty() && size < (1 << 24) {
            self.m.set_func_frame_objs(self.id.0, &self.frame_objs, size as u32);
        }
    }
}
