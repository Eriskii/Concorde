//! Panics (M1 temporary mode): call the program's `#[panic_handler]` with a zeroed `PanicInfo`; callers trap after.

use crate::fx::Fx;
use concorde_codegen::ir::FuncId;
use concorde_codegen::opcodes::*;

impl Fx<'_, '_, '_> {
    pub fn emit_panic_call(&mut self) {
        let Some(pf) = self.cx.panic_fn else { return };
        let off = match self.cx.panic_info {
            Some(o) => o,
            None => {
                let o = self.b.m.add_data(&[0u8; 64], 16);
                self.cx.panic_info = Some(o);
                o
            }
        };
        let p = self.tmp(TY_PTR);
        self.b.global_addr(p, false, off);
        let w = self.b.slot(TY_I64);
        self.b.copy(TY_I64, w, p);
        self.b.call(FuncId(pf), &[(TY_I64, w)], None);
    }
}
