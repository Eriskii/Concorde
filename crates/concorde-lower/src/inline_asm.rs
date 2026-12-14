//! Lowering of recorded AArch64 inline `asm!` blocks (`concorde_expand::builtins::asm::InlineAsm`).
//!
//! `concorde-expand` lowers each non-trivial `asm!(...)` into a marker block:
//! ```ignore
//! {
//!     let __concorde_asm_id: usize = <idx>;
//!     let _ = (&(<in_0>), &(<in_1>), ...); // or `let _ = ();`
//!     <out_0> = unsafe { ::core::mem::MaybeUninit::uninit().assume_init() };
//!     ... // one assignment per non-discard output
//! }
//! ```
//! Lowering intercepts that block, evaluates all input expressions and output places before touching physical
//! registers, loads `Vreg` inputs via `OP_VLD` (scratch `x9`, never touching `x0..x7`) and `Reg` inputs via
//! `OP_ARG`, emits the assembled AArch64 instruction words via `OP_INSN`, captures `Vreg` outputs via `OP_VST`
//! and `Reg` outputs via `OP_RETVAL`, and stores any GP results back to their target places.

use crate::R;
use crate::expr::V;
use crate::fx::Fx;
use crate::ty::TL;
use concorde_check::ast::k;
use concorde_codegen::opcodes::*;
use concorde_expand::builtins::asm::AsmRegClass;

fn asm_vreg_ty(size: u32) -> R<u8> {
    match size {
        1 => Ok(TY_I8),
        2 => Ok(TY_I16),
        4 => Ok(TY_I32),
        8 => Ok(TY_I64),
        16 => Ok(TY_I128),
        _ => Err(format!("inline asm vreg operand of unsupported size {size}")),
    }
}

fn asm_reg_ty(tl: &TL) -> R<u8> {
    if let Some(sc) = tl.sc
        && !matches!(sc, TY_F32 | TY_F64 | TY_I128)
    {
        return Ok(sc);
    }
    match tl.size {
        1 => Ok(TY_I8),
        2 => Ok(TY_I16),
        4 => Ok(TY_I32),
        8 => Ok(TY_I64),
        s => Err(format!("inline asm reg operand of unsupported size {s}")),
    }
}

impl Fx<'_, '_, '_> {
    fn unparen(&self, mut n: u32) -> u32 {
        while self.nk(n) == k::E_PAREN {
            n = self.kids(n)[0];
        }
        n
    }

    fn let_init(&self, stmt: u32) -> Option<u32> {
        if self.nk(stmt) != k::STMT_LET || self.fl(stmt) & k::F_LET_INIT == 0 {
            return None;
        }
        let kids = self.kids(stmt);
        let idx = if self.fl(stmt) & k::F_HAS_TY != 0 { 2 } else { 1 };
        kids.get(idx).copied()
    }

    /// If block statements `stmts` are a recorded `__concorde_asm_id` inline-asm block, returns its index into
    /// `self.cx.prov.ex.inline_asms`.
    pub(crate) fn inline_asm_id(&self, stmts: &[u32]) -> Option<usize> {
        let &s0 = stmts.first()?;
        if self.nk(s0) != k::STMT_LET {
            return None;
        }
        let pat = *self.kids(s0).first()?;
        if self.nk(pat) != k::PAT_IDENT || self.tb.body.res[pat as usize] != 0 {
            return None;
        }
        let sym = self.tb.body.payload[pat as usize];
        if self.cx.f.syms.get(sym as usize).map(String::as_str) != Some("__concorde_asm_id") {
            return None;
        }
        let init = self.unparen(self.let_init(s0)?);
        if self.nk(init) != k::E_LIT {
            return None;
        }
        Some(self.tb.body.litval[init as usize] as usize)
    }

    /// Lowers the recorded inline `asm!` block `idx` whose marker statements are `stmts`.
    pub(crate) fn lower_inline_asm(&mut self, idx: usize, stmts: &[u32]) -> R<V> {
        let asm = self
            .cx
            .prov
            .ex
            .inline_asms
            .get(idx)
            .cloned()
            .ok_or_else(|| format!("inline asm record {idx} missing"))?;
        if stmts.len() < 2 {
            return Err(format!("inline asm block {idx} missing input statement"));
        }
        // Statement 1: `let _ = (&(<in_0>), &(<in_1>), ...);` or `let _ = ();`.
        let init1 = self.unparen(self.let_init(stmts[1]).ok_or("inline asm input initializer missing")?);
        let raw_ins: Vec<u32> = if self.nk(init1) == k::E_TUPLE {
            self.kids(init1).into_iter().collect()
        } else if asm.inputs.len() == 1 {
            vec![init1]
        } else {
            return Err(format!("inline asm {idx}: expected tuple of {} inputs", asm.inputs.len()));
        };
        if raw_ins.len() != asm.inputs.len() {
            return Err(format!(
                "inline asm {idx}: {} input expressions for {} recorded inputs",
                raw_ins.len(),
                asm.inputs.len()
            ));
        }
        let in_exprs: Vec<u32> = raw_ins
            .into_iter()
            .map(|w| {
                let w = self.unparen(w);
                let inner = if self.nk(w) == k::E_REF { self.kids(w)[0] } else { w };
                self.unparen(inner)
            })
            .collect();

        // Statements 2..: one `<out_j> = unsafe { MaybeUninit::uninit().assume_init() };` per non-discard output.
        let outs: Vec<_> = asm.outputs.iter().filter(|o| !o.discard).cloned().collect();
        let out_stmts = &stmts[2..];
        if out_stmts.len() != outs.len() {
            return Err(format!(
                "inline asm {idx}: {} output statements for {} non-discard outputs",
                out_stmts.len(),
                outs.len()
            ));
        }
        let mut out_lhss = Vec::with_capacity(outs.len());
        for &os in out_stmts {
            let e = self.unparen(*self.kids(os).first().ok_or("inline asm output statement empty")?);
            if self.nk(e) != k::E_ASSIGN {
                return Err(format!("inline asm {idx}: output statement is not an assignment"));
            }
            out_lhss.push(self.kids(e)[0]);
        }

        // Phase 1: evaluate all input values and output target places before touching physical registers.
        let mark = self.temps.len();
        let mut vreg_ins = Vec::new();
        let mut reg_ins = Vec::new();
        for (inp, &expr) in asm.inputs.iter().zip(&in_exprs) {
            if inp.reg >= 8 {
                return Err(format!("inline asm {idx}: register index {} out of range", inp.reg));
            }
            let (v, ty) = self.expr_t(expr)?;
            let tl = self.tl(ty)?;
            match inp.class {
                AsmRegClass::Vreg => {
                    let vty = asm_vreg_ty(tl.size)?;
                    let pl = self.v_place(v, &tl);
                    let ptr = self.addr(pl);
                    vreg_ins.push((inp.reg, vty, ptr));
                }
                AsmRegClass::Reg => {
                    let ir = asm_reg_ty(&tl)?;
                    let s = if tl.sc.is_some_and(|sc| matches!(sc, TY_F32 | TY_F64)) {
                        let pl = self.v_place(v, &tl);
                        self.ld(pl, ir)
                    } else {
                        self.sc(v, ir)?
                    };
                    reg_ins.push((inp.reg, ir, s));
                }
            }
        }

        let mut vreg_outs = Vec::new();
        let mut reg_outs = Vec::new();
        for (out, &lhs) in outs.iter().zip(&out_lhss) {
            if out.reg >= 8 {
                return Err(format!("inline asm {idx}: output register index {} out of range", out.reg));
            }
            let lhs = self.unparen(lhs);
            let (pl, ty) = self.place_raw(lhs)?;
            let tl = self.tl(ty)?;
            match out.class {
                AsmRegClass::Vreg => {
                    let vty = asm_vreg_ty(tl.size)?;
                    let ptr = self.addr(pl);
                    vreg_outs.push((out.reg, vty, ptr, lhs));
                }
                AsmRegClass::Reg => {
                    let ir = asm_reg_ty(&tl)?;
                    let slot = self.tmp(ir);
                    reg_outs.push((out.reg, ir, slot, pl, tl, lhs));
                }
            }
        }

        // Phase 2 (`reg_role == 1` atomic run): load Vreg inputs (`OP_VLD` uses x9, never clobbers x0..x7),
        // load Reg inputs (`OP_ARG`), then emit the raw AArch64 instruction words.
        for &(reg, vty, ptr) in &vreg_ins {
            self.b.vld(vty, reg, ptr, 0);
        }
        for &(reg, ir, slot) in &reg_ins {
            self.b.op(OP_ARG, ir, reg as u16, 0, slot, 0);
        }
        for &word in &asm.insns {
            self.b.insn(word);
        }
        // If there is a single GP output in x1..x7, move it to x0 while still in `reg_role == 1` so `far.rs` keeps
        // the entire register sequence as one atomic run.
        if reg_outs.len() == 1 && reg_outs[0].0 != 0 {
            let r = reg_outs[0].0 as u32;
            self.b.insn(0xAA00_03E0 | (r << 16)); // mov x0, x{r}
        }

        // Phase 3 (`reg_role == 2` atomic run): capture Vreg outputs directly into their target memory (`OP_VST`,
        // scratch x9) and capture Reg outputs via `OP_RETVAL` (x0).
        for &(reg, vty, ptr, _) in &vreg_outs {
            self.b.vst(vty, reg, ptr, 0);
        }
        if reg_outs.len() == 1 {
            self.b.op(OP_RETVAL, reg_outs[0].1, 0, reg_outs[0].2, 0, 0);
        } else if reg_outs.len() > 1 {
            for (reg, ir, slot, _, _, _) in &reg_outs {
                if *reg == 0 {
                    self.b.op(OP_RETVAL, *ir, 0, *slot, 0, 0);
                }
            }
            for (reg, ir, slot, _, _, _) in &reg_outs {
                if *reg != 0 {
                    self.b.insn(0xAA00_03E0 | ((*reg as u32) << 16)); // mov x0, x{reg}
                    self.b.op(OP_RETVAL, *ir, 0, *slot, 0, 0);
                }
            }
        }

        // Phase 4: store GP output slots into their destination places and flush statement temporaries.
        for (_, ir, slot, pl, tl, lhs) in &reg_outs {
            if tl.sc.is_some_and(|sc| matches!(sc, TY_F32 | TY_F64)) {
                self.st(*pl, *ir, *slot);
            } else {
                self.store_v(*pl, V::Sc(*slot, *ir), tl);
            }
            self.set_flag_for(*lhs);
        }
        for (_, _, _, lhs) in &vreg_outs {
            self.set_flag_for(*lhs);
        }
        self.flush_temps(mark)?;
        if asm.noreturn {
            self.b.trap();
            self.b.block();
        }
        Ok(V::Zst)
    }
}
