//! Frame slots out of direct reach (`IR.md`, "Frame and slots"). A function whose slots do not all fit the scaled
//! offsets of their accesses (`FuncBuilder::allow_far`) is rewritten when it is finished so that every access is
//! direct: each operand slot out of reach goes through a scratch area low in the frame. Before the op, `FrameAddr` of
//! the far slot and `Load`s copy it into scratch; the op works on the scratch copy; after it, `Store`s copy written
//! ones back. Ops that pass values in registers (arguments, parameters, call results, machine-instruction runs) move
//! as one run: the loads go before its first op, the stores after its last, since the copies use x0..x3 and x9.
//! `CopyN` with a far side becomes `Memcpy` between two `FrameAddr`s.

use crate::ir::*;
use crate::opcodes::*;

/// Bytes of the scratch area: two pointer slots, then the copies (each 16-aligned).
pub const SCRATCH: u32 = 256;

/// One slot operand of an op: field (0 `d`, 1 `a`, 2 `b`), bytes accessed, read or written, reach limit (the
/// offset plus the bytes must not pass it).
#[derive(Clone, Copy)]
pub struct Opnd {
    pub field: u8,
    pub size: u32,
    pub input: bool,
    pub lim: u32,
}

fn tsz(ty: u8) -> u32 {
    1 << TY_LOG2[ty as usize]
}

/// The direct reach of an access of `size` bytes (one scalar; 16 is two words).
fn reach(size: u32) -> u32 {
    match size {
        1 => 4096,
        2 => 8192,
        4 => 16384,
        _ => 32768,
    }
}

/// Zero-allocation slot operands of `op` (`CopyN`'s frame ranges and `FrameAddr`'s target are not among them).
fn op_operands(op: &Op) -> ([Opnd; 3], usize) {
    let t = tsz(op.ty);
    let sub = (op.flags & 7) as u8;
    let i = |field, size| Opnd { field, size, input: true, lim: reach(size) };
    let o = |field, size| Opnd { field, size, input: false, lim: reach(size) };
    // A value and its flag byte (overflow pairs, compare-and-swap): the byte's reach.
    let pair = |field, size| Opnd { field, size, input: false, lim: 4096 };
    let z = Opnd { field: 0, size: 0, input: false, lim: 0 };
    let a1 = |x| ([x, z, z], 1);
    let a2 = |x, y| ([x, y, z], 2);
    let a3 = |x, y, w| ([x, y, w], 3);
    match op.code {
        OP_CONST => a1(o(0, t)),
        OP_COPY | OP_TRUNC => a2(o(0, t), i(1, t)),
        OP_GLOBALADDR | OP_FUNCADDR | OP_FRAMEADDR | OP_TLSADDR | OP_PARAMADDR => a1(o(0, 8)),
        OP_LOAD | OP_ATOMIC_LOAD => a2(o(0, t), i(1, 8)),
        OP_STORE | OP_ATOMIC_STORE => a2(i(0, 8), i(1, t)),
        OP_MEMCPY => a2(i(0, 8), i(1, 8)),
        OP_PTRIDX => a3(o(0, 8), i(1, 8), i(2, 8)),
        OP_LOAD_IDX => a3(o(0, t), i(1, 8), i(2, 8)),
        OP_STORE_IDX => a3(i(0, 8), i(1, t), i(2, 8)),
        OP_ADD..=OP_SREM | OP_FADD..=OP_FDIV => a3(o(0, t), i(1, t), i(2, t)),
        OP_ADDI..=OP_ASHRI | OP_XORI | OP_NEG | OP_NOT | OP_FNEG | OP_FSQRT => a2(o(0, t), i(1, t)),
        OP_ZEXT | OP_SEXT | OP_SITOFP | OP_UITOFP => a2(o(0, t), i(1, tsz(sub))),
        OP_FPTOSI | OP_FPTOUI => a2(o(0, t), i(1, if sub == 0 { 4 } else { 8 })),
        OP_FPEXT => a2(o(0, 8), i(1, 4)),
        OP_FPTRUNC => a2(o(0, 4), i(1, 8)),
        OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S if sub == 2 => a3(o(0, t), i(1, t), i(2, t)),
        OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S if sub == 3 => a2(o(0, t), i(1, t)),
        OP_ADDOVF_U..=OP_MULOVF_S => a3(pair(0, t + 1), i(1, t), i(2, t)),
        OP_ICMP_EQ..=OP_ICMP_SLE if sub == 1 => a2(o(0, 1), i(1, t)),
        OP_ICMP_EQ..=OP_ICMP_SLE | OP_FCMP_EQ..=OP_FCMP_GE => a3(o(0, 1), i(1, t), i(2, t)),
        OP_JMPNZ | OP_JMPZ => a1(i(1, 1)),
        OP_JMP_EQ..=OP_JMP_SLE if sub == 1 => a1(i(1, t)),
        OP_JMP_EQ..=OP_JMP_SLE => a2(i(1, t), i(2, t)),
        OP_RETI => a1(i(1, t)),
        OP_PARAM | OP_PARAMF | OP_PARAMSTK | OP_RETVAL | OP_RETVALF => a1(o(0, t)),
        OP_ARG | OP_ARGS | OP_ARGF | OP_ARGSTK => a1(i(1, t)),
        OP_CALLIND | OP_TAILCALLIND | OP_VLD | OP_ZLD => a1(i(1, 8)),
        OP_VST | OP_ZST => a1(i(0, 8)),
        OP_ATOMIC_XCHG | OP_FETCH_ADD..=OP_FETCH_NAND => a3(o(0, t), i(1, 8), i(2, t)),
        OP_ATOMIC_CAS => a3(pair(0, t + 1), i(1, 8), Opnd { field: 2, size: 2 * t, input: true, lim: 4096 }),
        OP_SELECT if sub == 0 => a3(o(0, t), i(1, 1), Opnd { field: 2, size: 2 * t, input: true, lim: 4096 }),
        OP_SELECT => a3(o(0, t), i(1, 1), i(2, t)),
        OP_MULHU | OP_MULHS => a3(o(0, t), i(1, t), i(2, t)),
        OP_MADD | OP_MSUB => a3(o(0, t), Opnd { field: 1, size: 2 * t, input: true, lim: 4096 }, i(2, t)),
        OP_BITOP if sub == 3 => a3(o(0, t), i(1, t), i(2, t)),
        OP_BITOP => a2(o(0, t), i(1, t)),
        OP_SIMD64 if op.ty == TY_I128 => a3(o(0, 16), i(1, 16), i(2, 16)),
        OP_SIMD64 if sub == 0 => a2(o(0, 8), i(1, 1)),
        OP_SIMD64 => a3(o(0, 8), i(1, 8), i(2, 8)),
        _ => ([z, z, z], 0),
    }
}

/// The slot operands of `op` (`CopyN`'s frame ranges and `FrameAddr`'s target are not among them).
pub fn operands(op: &Op) -> Vec<Opnd> {
    let (arr, n) = op_operands(op);
    arr[..n].to_vec()
}

/// Whether any op in `ops` accesses a frame slot (including sub-fields of larger stack objects or `CopyN` endpoints)
/// beyond its direct scaled-immediate reach.
pub fn has_far_op(ops: &[Op]) -> bool {
    for op in ops {
        if op.code == OP_COPYN && (op.d >= 4096 || op.a >= 4096) {
            return true;
        }
        let (opnds, n) = op_operands(op);
        for od in &opnds[..n] {
            let off = match od.field {
                0 => op.d,
                1 => op.a,
                _ => op.b,
            };
            if off + od.size > od.lim {
                return true;
            }
        }
    }
    false
}

/// How an op takes part in passing values in registers: 1 sets registers a later op reads (arguments, calls,
/// machine instructions), 2 reads registers an earlier op set (parameters, call results, vector stores), 0 neither.
fn reg_role(code: u8) -> u8 {
    match code {
        OP_ARG | OP_ARGS | OP_ARGF | OP_ARGSTK | OP_VLD | OP_ZLD | OP_INSN | OP_RAW_A64 | OP_CALL | OP_CALLIND
        | OP_CALLEXT | OP_TAILCALL | OP_TAILCALLIND => 1,
        OP_RETVAL | OP_RETVALF | OP_PARAM | OP_PARAMF | OP_PARAMSTK | OP_VST | OP_ZST => 2,
        _ => 0,
    }
}

fn field(op: &mut Op, f: u8) -> &mut u32 {
    match f {
        0 => &mut op.d,
        1 => &mut op.a,
        _ => &mut op.b,
    }
}

/// Scalar pieces covering `n` bytes: (offset, type).
fn pieces(n: u32) -> Vec<(u32, u8)> {
    let mut v = vec![];
    let mut k = 0;
    while k < n {
        let (s, ty) = [(8, TY_I64), (4, TY_I32), (2, TY_I16), (1, TY_I8)]
            .into_iter()
            .find(|&(s, _)| k + s <= n && k % s == 0)
            .unwrap();
        v.push((k, ty));
        k += s;
    }
    v
}

/// Rewrites the ops `prologue..m.n_ops` of the function being finished (blocks `first_block..` are its) so that
/// every slot access is direct, with `scratch` (`SCRATCH` bytes, in reach) for the copies.
pub fn legalize(m: &mut ModuleBuf, prologue: usize, first_block: usize, scratch: u32) -> Result<(), String> {
    let old: Vec<Op> = m.ops.as_slice()[prologue..m.n_ops].to_vec();
    let end = m.n_ops;
    let mut starts: Vec<(usize, usize)> = vec![];
    let mut is_start = vec![false; old.len() + 1];
    for b in first_block..m.n_blocks {
        let f = m.block_first_op.as_slice()[b] as usize;
        if f >= prologue && f <= end {
            starts.push((b, f - prologue));
            is_start[f - prologue] = true;
        }
    }
    for op in &old {
        m.bound_words -= op_bound(op) as u64;
    }
    m.n_ops = prologue;
    let (p0, p1) = (scratch, scratch + 8);
    let mut newpos = vec![0u32; old.len() + 1];
    let mut i = 0;
    while i < old.len() {
        // The unit: one op, or a run of register-passing ops (a run ends where a producer follows a consumer, or at
        // a block start).
        let mut j = i + 1;
        if reg_role(old[i].code) != 0 {
            let mut consumed = reg_role(old[i].code) == 2;
            while j < old.len() && !is_start[j] {
                match reg_role(old[j].code) {
                    0 => break,
                    1 if consumed => break,
                    2 => consumed = true,
                    _ => {}
                }
                j += 1;
            }
        }
        newpos[i] = m.n_ops as u32;
        // `CopyN` reaches 4 KiB on both sides.
        let c = old[i];
        if c.code == OP_COPYN && (c.d >= 4096 || c.a >= 4096) {
            m.push(Op { code: OP_FRAMEADDR, ty: TY_PTR, flags: u16::from(c.d >= (1 << 24)), d: p0, a: c.d, b: 0 });
            m.push(Op { code: OP_FRAMEADDR, ty: TY_PTR, flags: u16::from(c.a >= (1 << 24)), d: p1, a: c.a, b: 0 });
            m.push(Op { code: OP_MEMCPY, ty: TY_I8, flags: 0, d: p0, a: p1, b: c.b });
            i = j;
            continue;
        }
        // Far operands of the unit, one scratch copy per (slot, bytes): (far offset, bytes, copy, read, written).
        let mut copies: Vec<(u32, u32, u32, bool, bool)> = vec![];
        let mut next = scratch + 16;
        let mut ops: Vec<Op> = old[i..j].to_vec();
        for op in ops.iter_mut() {
            let (opnds, n_opnds) = op_operands(op);
            for &od in &opnds[..n_opnds] {
                let off = *field(op, od.field);
                if off + od.size <= od.lim {
                    continue;
                }
                let at = match copies.iter().position(|c| c.0 == off && c.1 == od.size) {
                    Some(k) => k,
                    None => {
                        let align = if od.size <= 8 { 8 } else { 16 };
                        let slot = (next + align - 1) & !(align - 1);
                        let end_slot = slot + ((od.size + align - 1) & !(align - 1));
                        if end_slot > scratch + SCRATCH {
                            return Err(format!("far slots: more than {SCRATCH} B of far operands in one run"));
                        }
                        copies.push((off, od.size, slot, false, false));
                        next = end_slot;
                        copies.len() - 1
                    }
                };
                copies[at].3 |= od.input;
                copies[at].4 |= !od.input;
                *field(op, od.field) = copies[at].2;
            }
        }
        for &(off, n, tmp, read, _) in &copies {
            if read {
                m.push(Op { code: OP_FRAMEADDR, ty: TY_PTR, flags: u16::from(off >= (1 << 24)), d: p0, a: off, b: 0 });
                for (k, ty) in pieces(n) {
                    m.push(Op { code: OP_LOAD, ty, flags: 0, d: tmp + k, a: p0, b: k });
                }
            }
        }
        for (k, op) in ops.into_iter().enumerate() {
            if k > 0 {
                newpos[i + k] = m.n_ops as u32;
            }
            m.push(op);
        }
        for &(off, n, tmp, _, written) in &copies {
            if written {
                m.push(Op { code: OP_FRAMEADDR, ty: TY_PTR, flags: u16::from(off >= (1 << 24)), d: p0, a: off, b: 0 });
                for (k, ty) in pieces(n) {
                    m.push(Op { code: OP_STORE, ty, flags: 0, d: p0, a: tmp + k, b: k });
                }
            }
        }
        i = j;
    }
    newpos[old.len()] = m.n_ops as u32;
    for (b, f) in starts {
        m.block_first_op.as_mut_slice()[b] = newpos[f];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::FuncBuilder;
    use concorde_gpu::MetalContext;

    #[test]
    fn composite_subfield_jmpnz_without_allow_far_triggers_out_of_reach_retry() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 8 }).unwrap();
        let f = m.declare_func();
        let mut b = FuncBuilder::new(&mut m, f, 0);
        let target = b.new_block();
        // Large composite slot (size > 16) places offset 22_616 past byte reach (4096) without tripping `slot_bytes`.
        let _pad = b.slot_bytes(22_616, 8);
        let obj = b.slot_bytes(24, 8);
        assert!(obj >= 22_616);
        b.jmp_nz(obj, target);
        b.place(target);
        b.ret();
        assert!(b.needs_far(), "needs_far must detect narrow sub-field access on composite slot");
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || b.finish()));
        let p = err.expect_err("finish without allow_far must panic with out-of-direct-reach so lower retries");
        let msg = p
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| p.downcast_ref::<&str>().copied())
            .unwrap_or_default();
        assert!(msg.contains("out of direct reach"), "unexpected panic: {msg}");
    }

    #[test]
    fn composite_subfield_jmpnz_with_allow_far_and_small_reserve_legalizes() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 8 }).unwrap();
        let f = m.declare_func();
        let mut b = FuncBuilder::new(&mut m, f, 0);
        // Mirrors `concorde-lower`'s retry path (`allow_far` + `reserve_small`): standalone narrow slots stay < 4096
        // so `self.far` stays `Some((scratch, false))` until `has_far_op` scans the emitted ops.
        b.allow_far();
        b.reserve_small(3328);
        let target = b.new_block();
        let _pad = b.slot_bytes(20_000, 8);
        let obj = b.slot_bytes(24, 8);
        assert!(obj >= 22_000);
        b.jmp_nz(obj, target);
        b.jmp_z(obj, target);
        b.place(target);
        b.ret();
        assert!(b.needs_far());
        b.finish();
        assert!(!has_far_op(m.ops()), "far::legalize must rewrite all far OP_JMPNZ/OP_JMPZ operands");
    }

    #[test]
    fn far_frame_over_16mib_sets_sub1_on_synthesized_frameaddr() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 8 }).unwrap();
        let f = m.declare_func();
        let mut b = FuncBuilder::new(&mut m, f, 0);
        b.allow_far();
        let _huge = b.slot_bytes((16 << 20) + 64, 16);
        let far_slot = b.slot(TY_I64);
        assert!(far_slot >= (1 << 24));
        let dst = b.slot(TY_I64);
        b.copy(TY_I64, dst, far_slot);
        b.ret();
        b.finish();
        assert!(!has_far_op(m.ops()));
        let fa_ops: Vec<Op> = m.ops().iter().copied().filter(|op| op.code == OP_FRAMEADDR).collect();
        assert!(!fa_ops.is_empty(), "expected synthesized OP_FRAMEADDR for >= 16 MiB slot");
        assert!(
            fa_ops.iter().all(|op| op.a < (1 << 24) || (op.flags & 7) == 1),
            "OP_FRAMEADDR with offset >= 16 MiB must set sub=1: {fa_ops:?}"
        );
    }
}
