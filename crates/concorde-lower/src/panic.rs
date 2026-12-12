//! The panics of checks (overflow, division, shifts, bounds): a cold block per check site that calls the
//! `core::panicking` lang item rustc's MIR `Assert` calls, with the site's location, and the call into the panic
//! handler (`panic_impl`, the `#[panic_handler]` fn) at the end of `core::panicking::panic_fmt`.

use crate::R;
use crate::expr::V;
use crate::fx::Fx;
use crate::inst::Key;
use concorde_codegen::ir::{Block, Slot};
use concorde_codegen::opcodes::*;
use concorde_ty::consts::ty;

/// A check's cold block: the lang item to call (a path under `core::panicking`), its `usize` arguments and the site.
pub struct PanicSite {
    pub blk: Block,
    pub lang: &'static str,
    pub args: Vec<Slot>,
    pub site: u32,
    /// The landing pad of the call (the live drop entries at the check).
    pub unwind: u32,
}

impl Fx<'_, '_, '_> {
    /// A block that panics through `core::panicking::<lang>(args.., location of the current site)`; the caller
    /// branches to it. The blocks are emitted at the end of the function.
    pub fn panic_block(&mut self, lang: &'static str, args: &[Slot]) -> Block {
        let blk = self.b.new_block();
        let unwind = self.unwind_pad();
        self.panics.push(PanicSite { blk, lang, args: args.to_vec(), site: self.site, unwind });
        blk
    }

    pub fn emit_panics(&mut self) -> R<()> {
        for p in std::mem::take(&mut self.panics) {
            self.b.place(p.blk);
            self.site = p.site;
            let path = format!("core::panicking::{}", p.lang);
            let def = self.cx.f.def(&path).ok_or_else(|| format!("no lang item fn {path}"))?;
            let usize_ty = ty::UINT0 + 5;
            let vals: Vec<(V, u32)> = p.args.iter().map(|&s| (V::Sc(s, TY_I64), usize_ty)).collect();
            let saved = self.unwind_override.replace(p.unwind);
            self.call_def(def, vec![], vals, ty::NEVER)?;
            self.unwind_override = saved;
        }
        Ok(())
    }

    /// `panic_impl(info)`, declared `extern "Rust"` in `panic_fmt`: the program's `#[panic_handler]` fn.
    pub fn panic_impl_call(&mut self, vals: &[(V, u32)], ret: u32) -> R<V> {
        let h = self.cx.panic_handler.ok_or("a panic needs a `#[panic_handler]` function")?;
        let f = self.cx.func_id(self.b.m, Key::item(h, vec![]));
        self.emit_call(crate::call::Target::Direct(f), vals, ret)
    }
}
