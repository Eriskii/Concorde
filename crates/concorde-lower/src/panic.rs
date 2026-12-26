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

/// A check's cold block: the lang item to call (a path under `core::panicking`), its `0..=2` `usize` arguments
/// stored inline (zero heap allocation per check site), and the site.
pub struct PanicSite {
    pub blk: Block,
    pub lang: &'static str,
    pub args: [Slot; 2],
    pub n_args: u8,
    /// Pre-captured `#[track_caller]` location slot (if any) and source byte offset at `panic_block` time.
    pub caller_loc: Option<Slot>,
    pub site_byte: u32,
    /// The landing pad of the call (the live drop entries at the check).
    pub unwind: u32,
}

impl Fx<'_, '_, '_> {
    /// A block that panics through `core::panicking::<lang>(args.., location of the current site)`; the caller
    /// branches to it. The blocks are emitted at the end of the function.
    pub fn panic_block(&mut self, lang: &'static str, args: &[Slot]) -> Block {
        debug_assert!(args.len() <= 2);
        let blk = self.b.new_block();
        let unwind = self.unwind_pad();
        let caller_loc = self.caller_loc;
        let site_byte = if caller_loc.is_some() { u32::MAX } else { self.current_site_byte() };
        let mut inline_args = [0u32; 2];
        let n_args = args.len().min(2);
        inline_args[..n_args].copy_from_slice(&args[..n_args]);
        self.panics.push(PanicSite { blk, lang, args: inline_args, n_args: n_args as u8, caller_loc, site_byte, unwind });
        blk
    }

    pub fn emit_panics(&mut self) -> R<()> {
        for p in std::mem::take(&mut self.panics) {
            self.b.place(p.blk);
            let loc = self.location_slot_for(p.caller_loc, p.site_byte)?;
            let def =
                self.cx.def_at("core::panicking::", p.lang).ok_or_else(|| format!("no lang item fn {}", p.lang))?;
            let usize_ty = ty::UINT0 + 5;
            let mut vals = Vec::with_capacity(p.n_args as usize);
            for &s in &p.args[..p.n_args as usize] {
                vals.push((V::Sc(s, TY_I64), usize_ty));
            }
            let saved_unwind = self.unwind_override.replace(p.unwind);
            let saved_loc = self.caller_loc.replace(loc);
            let res = self.call_def(def, vec![], vals, ty::NEVER);
            self.caller_loc = saved_loc;
            self.unwind_override = saved_unwind;
            res?;
        }
        Ok(())
    }

    /// `panic_impl(info)`, declared `extern "Rust"` in `panic_fmt`: the program's `#[panic_handler]` fn.
    pub fn panic_impl_call(&mut self, vals: &[(V, u32)], ret: u32) -> R<V> {
        // A const panic is a failed compile-time evaluation, never a call to the runtime panic handler.
        // Emit a trap rather than failing lowering so untaken panic branches in const functions still lower.
        if self.cx.ceval.mode {
            self.b.trap();
            self.b.block();
            return Ok(V::Zst);
        }
        let h = self.cx.panic_handler.ok_or("a panic needs a `#[panic_handler]` function")?;
        let f = self.cx.func_id(self.b.m, Key::item(h, vec![]));
        self.emit_call(crate::call::Target::Direct(f), vals, ret)
    }
}
