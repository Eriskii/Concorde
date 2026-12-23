//! Per-function state: the frame, temporaries, scopes with drop flags, loops, and the function prologue and epilogue.

use crate::R;
use crate::cx::Cx;
use crate::inst::{Key, kind};
use concorde_check::typed::{ClosT, TypedBody};
use concorde_codegen::builder::FuncBuilder;
use concorde_codegen::ir::{Block, FuncId, ModuleBuf, Slot};
use concorde_codegen::opcodes::*;
use concorde_ty::solve_cpu::tcx::FxMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Base {
    Fr(u32),
    Ptr(Slot),
    /// Aggregate frame object above slots (`finish` patches `FrameAddr` so narrow slots keep direct reach).
    Far(u32),
    /// Coroutine body object (`coro_live.rs` chooses coroutine vs frame and patches address ops).
    Obj(u32),
    /// `>= 16 MiB` frame object above the far area.
    Huge(u32),
}

#[derive(Clone, Copy, Debug)]
pub struct Pl {
    pub b: Base,
    pub off: u32,
    pub meta: Option<Slot>,
}

/// Active inlined callee frame (`inline.rs`): redirects early `return` to `ret_dst` + `exit_blk`.
#[derive(Clone, Copy, Debug)]
pub struct InlineFrame {
    pub def: u32,
    pub ret_ty: u32,
    pub ret_dst: Option<Pl>,
    pub exit_blk: Block,
    pub scope_depth: usize,
    pub marks: (usize, usize),
}

impl InlineFrame {
    pub const EMPTY: InlineFrame = InlineFrame { def: 0, ret_ty: 0, ret_dst: None, exit_blk: Block(0), scope_depth: 0, marks: (0, 0) };
}

#[derive(Clone, Copy)]
pub struct DropEnt {
    pub pl: Pl,
    pub ty: u32,
    pub flag: Slot,
    pub seq: u32,
    /// Temporary drop scope depth (dropped deepest first, newest first within a depth).
    pub depth: u32,
}

pub const TRY_LABEL: u32 = u32::MAX - 1;

pub struct LoopCx {
    pub label: u32,
    pub brk: Block,
    pub cont: Option<Block>,
    pub res: Option<Pl>,
    pub depth: usize,
    pub node: u32,
    /// `(temps.len(), arg_ents.len())` at loop entry for `break`/`continue` drops.
    pub marks: (usize, usize),
}

pub struct CloEnv {
    pub info: ClosT,
    pub env_ptr: Slot,
    pub offs: Vec<u32>,
}

#[derive(Clone, Copy)]
pub struct CoroObj {
    pub size: u32,
    pub align: u32,
    pub niche: Option<concorde_layout::abi::Niche>,
    pub stmt: u32,
    pub scoped: bool,
}

/// Coroutine body lowering state (`coro.rs`, `coro_live.rs`).
pub struct CoroFx {
    pub flavor: u32,
    pub env: Slot,
    pub too_aligned: bool,
    pub immovable: bool,
    pub objs: Vec<CoroObj>,
    pub n_up: u32,
    pub addr_ops: Vec<(usize, u32, u32)>,
    pub events: Vec<(u32, u8, u32)>,
    pub tag_ops: Vec<usize>,
    pub saves: Vec<(Block, Block)>,
    pub restores: Vec<(Block, Block)>,
    pub drop_paths: Vec<Block>,
    pub zero: Slot,
    pub scoped: Vec<(u32, usize)>,
    pub flag_slots: Vec<Slot>,
    pub param_caps: usize,
    pub cap_local: FxMap<usize, Pl>,
    pub stmt_objs: Vec<Vec<u32>>,
    pub keeps: Vec<Vec<u32>>,
    pub super_let: bool,
    pub sync_drops: bool,
    pub arg: Pl,
    pub arg_ty: u32,
    pub mode: Slot,
    pub resumes: Vec<Block>,
    pub suspend_live: Vec<Vec<DropEnt>>,
    pub scratch: [Slot; 3],
    pub state_ty: u32,
    pub yield_ty: u32,
    pub value_ty: u32,
    pub dispatch: Block,
    pub start: Block,
    pub start_ents: Vec<DropEnt>,
    pub node: u32,
    pub cty: u32,
}

/// Reusable per-shard heap collections pooled on [`Cx::fx_scratch`] across lowered functions.
#[derive(Default)]
pub struct FxScratch {
    pub locals: FxMap<u32, (Pl, u32)>,
    pub lflag: FxMap<u32, Slot>,
    pub temps: Vec<DropEnt>,
    pub or_sel: FxMap<u32, Slot>,
    pub or_force: FxMap<u32, Slot>,
    pub guard_ptrs: FxMap<u32, Slot>,
    pub guard_aliased: Vec<u32>,
    pub guard_refs: Vec<u32>,
    pub cap_ents: Vec<(u32, Vec<u32>, Slot)>,
    pub scopes: Vec<Vec<DropEnt>>,
    pub free_scopes: Vec<Vec<DropEnt>>,
    pub loops: Vec<LoopCx>,
    pub flags: Vec<Slot>,
    pub panics: Vec<crate::panic::PanicSite>,
    pub far_ops: Vec<usize>,
    pub far_objs: Vec<(u32, u32)>,
    pub huge_ops: Vec<usize>,
    pub tmemo: FxMap<u32, u32>,
    pub temp_moved: FxMap<Slot, Vec<(u32, u32)>>,
    pub box_temps: Vec<(Base, Pl, u32)>,
    pub fields_only: Vec<Slot>,
    pub open_temps: Vec<Slot>,
    pub dropping: Vec<u32>,
    pub part_flags: FxMap<Slot, Vec<(Vec<u32>, Slot)>>,
    pub pads: FxMap<Vec<u32>, Block>,
    pub pending_pads: Vec<(Block, Vec<DropEnt>)>,
    pub arg_ents: Vec<DropEnt>,
    pub or_alias: FxMap<u32, u32>,
    pub level_stack: Vec<Option<u32>>,
    pub built_args: Vec<Pl>,
}

macro_rules! for_scratch_fields {
    ($m:ident) => {
        $m!(
            locals, lflag, temps, or_sel, or_force, guard_ptrs, guard_aliased, guard_refs, cap_ents,
            loops, flags, panics, far_ops, far_objs, huge_ops, tmemo, temp_moved, box_temps, fields_only,
            open_temps, dropping, part_flags, pads, pending_pads, arg_ents, or_alias, level_stack,
            built_args
        )
    };
}

impl FxScratch {
    const MAX_FREE_SCOPES: usize = 16;

    /// Clears every pooled collection while retaining warm heap capacity (and ensures `scopes` has 1 empty root vec).
    pub fn clear_for_reuse(&mut self) {
        macro_rules! clear_all {
            ($($f:ident),*) => { $(self.$f.clear();)* };
        }
        for_scratch_fields!(clear_all);
        while self.scopes.len() > 1 {
            let mut s = self.scopes.pop().unwrap();
            if self.free_scopes.len() < Self::MAX_FREE_SCOPES {
                s.clear();
                self.free_scopes.push(s);
            }
        }
        if let Some(root) = self.scopes.first_mut() {
            root.clear();
        } else {
            self.scopes.push(self.free_scopes.pop().unwrap_or_default());
        }
    }
}

pub struct Fx<'c, 'a, 'm> {
    pub cx: &'c mut Cx<'a>,
    pub b: FuncBuilder<'m>,
    pub tb: std::sync::Arc<TypedBody>,
    pub args: Vec<u32>,
    pub locals: FxMap<u32, (Pl, u32)>,
    pub lflag: FxMap<u32, Slot>,
    pub temps: Vec<DropEnt>,
    pub extending: bool,
    pub place_ext: bool,
    pub extend_to: usize,
    pub ext_at: Option<(usize, usize)>,
    pub reg_temp_flag: Slot,
    pub or_sel: FxMap<u32, Slot>,
    pub or_force: FxMap<u32, Slot>,
    pub guard_bind: bool,
    pub guard_ptrs: FxMap<u32, Slot>,
    pub guard_aliased: Vec<u32>,
    pub guard_refs: Vec<u32>,
    pub cap_ents: Vec<(u32, Vec<u32>, Slot)>,
    pub super_ext: bool,
    pub hold_temps: bool,
    pub scopes: Vec<Vec<DropEnt>>,
    pub free_scopes: Vec<Vec<DropEnt>>,
    pub loops: Vec<LoopCx>,
    pub ret_ty: u32,
    pub sret: Option<Slot>,
    pub flags: Vec<Slot>,
    pub init_blk: Block,
    pub body_blk: Block,
    pub panics: Vec<crate::panic::PanicSite>,
    pub caller_loc: Option<Slot>,
    pub site: u32,
    pub site_tok: Option<u32>,
    pub far_size: u32,
    pub far_align: u32,
    pub far_ops: Vec<usize>,
    pub far_objs: Vec<(u32, u32)>,
    pub huge_size: u64,
    pub huge_align: u32,
    pub huge_ops: Vec<usize>,
    pub tmemo: FxMap<u32, u32>,
    pub clo: Option<CloEnv>,
    pub promote: bool,
    pub temp_moved: FxMap<Slot, Vec<(u32, u32)>>,
    pub box_temps: Vec<(Base, Pl, u32)>,
    pub fields_only: Vec<Slot>,
    pub open_temps: Vec<Slot>,
    pub open_drop: bool,
    pub dropping: Vec<u32>,
    pub move_cands: Option<FxMap<u32, Vec<Vec<u32>>>>,
    pub part_flags: FxMap<Slot, Vec<(Vec<u32>, Slot)>>,
    pub unwinds: bool,
    pub ent_seq: u32,
    pub pads: FxMap<Vec<u32>, Block>,
    pub pending_pads: Vec<(Block, Vec<DropEnt>)>,
    pub unwind_override: Option<u32>,
    pub arg_ents: Vec<DropEnt>,
    pub become_call: Option<u32>,
    pub cur_call: Option<u32>,
    pub promote_base: bool,
    pub or_roots: Option<Vec<u32>>,
    pub or_alias: FxMap<u32, u32>,
    pub edition: u16,
    pub tail_level: Option<u32>,
    pub term_block: bool,
    pub level_stack: Vec<Option<u32>>,
    pub callee_nounwind: bool,
    pub nounwind: bool,
    /// Function uses the platform C ABI (AAPCS64 / Darwin ARM64 or System V AMD64) instead of internal ABI.
    pub c_abi: bool,
    pub terminate: [Option<Block>; 2],
    pub coro: Option<Box<CoroFx>>,
    /// Direct destination for aggregates/blocks/calls (`expr_dest` / `take_dest`).
    pub dest: Option<(u32, Pl, u32)>,
    pub sc_dest: Option<(u32, Slot, u8)>,
    pub sret_dst: Option<(u32, Pl)>,
    pub sc_call_dst: Option<(u32, Slot)>,
    pub built_args: Vec<Pl>,
    pub inline_frames: [InlineFrame; 5],
    pub inline_depth: u8,
    pub inline_root_user: bool,
    /// High-water mark of `Base::Fr` slot offsets (`place.rs` promotes 17..=32 B SROA while `< 2048`).
    pub(crate) fr_top: u32,
}

/// Outgoing stack-argument reservation (bytes) at the bottom of each frame.
/// AArch64 has 8 GPR arg regs (`192 B` covers 32 args); `x86_64` has 6 GPR arg regs so 32-arg SIMD constructors
/// (e.g. `_mm256_setr_epi8` + `sret`) spill >192 B. Keeping `192 B` on AArch64 keeps host frames bit-identical.
pub const OUT_ARGS: u32 = 192;
pub const OUT_ARGS_X86: u32 = 512;

#[inline]
pub const fn out_args_for(is_x86: bool) -> u32 {
    if is_x86 { OUT_ARGS_X86 } else { OUT_ARGS }
}

impl<'c, 'a, 'm> Fx<'c, 'a, 'm> {
    pub fn new(
        cx: &'c mut Cx<'a>,
        m: &'m mut ModuleBuf,
        fid: FuncId,
        tb: std::sync::Arc<TypedBody>,
        args: Vec<u32>,
    ) -> Self {
        let out_args = out_args_for(cx.target.arch == concorde_load::Arch::X86_64);
        let mut b = FuncBuilder::new(m, fid, out_args);
        if !cx.ceval.mode && cx.opt_policy().mid_opt.any() {
            b.enable_frame_objs();
        }
        let fr_top = out_args + cx.small_reserve;
        if cx.small_reserve > 0 {
            // The retry of a function with slots out of direct reach: what does not fit the pool is far
            // (`far::legalize`); the scratch area for that comes first, in reach.
            b.allow_far();
            b.reserve_small(cx.small_reserve);
        }
        let init_blk = b.new_block();
        let body_blk = b.new_block();
        let unwinds = b.m.personality.is_some();
        // Lowered again for colouring (`colour.rs`): its objects are tracked, its control flow rebuilt at the end.
        let coro = cx.colour_retry.then(|| {
            b.placed = Some(vec![]);
            Box::new(CoroFx::colour())
        });
        let inline_root_user = cx.in_user_crates(tb.def);
        let mut sc = cx.fx_scratch.take().unwrap_or_default();
        if sc.scopes.is_empty() {
            sc.scopes.push(Vec::new());
        }
        Fx {
            cx,
            b,
            tb,
            args,
            locals: sc.locals,
            lflag: sc.lflag,
            temps: sc.temps,
            extending: false,
            place_ext: false,
            extend_to: 0,
            ext_at: None,
            reg_temp_flag: 0,
            or_sel: sc.or_sel,
            or_force: sc.or_force,
            guard_bind: false,
            guard_ptrs: sc.guard_ptrs,
            guard_aliased: sc.guard_aliased,
            guard_refs: sc.guard_refs,
            cap_ents: sc.cap_ents,
            super_ext: false,
            hold_temps: false,
            scopes: sc.scopes,
            free_scopes: sc.free_scopes,
            loops: sc.loops,
            ret_ty: 0,
            sret: None,
            flags: sc.flags,
            init_blk,
            body_blk,
            panics: sc.panics,
            caller_loc: None,
            site: u32::MAX,
            site_tok: None,
            far_size: 0,
            far_align: 16,
            far_ops: sc.far_ops,
            far_objs: sc.far_objs,
            huge_size: 0,
            huge_align: 16,
            huge_ops: sc.huge_ops,
            tmemo: sc.tmemo,
            clo: None,
            promote: false,
            temp_moved: sc.temp_moved,
            box_temps: sc.box_temps,
            fields_only: sc.fields_only,
            open_temps: sc.open_temps,
            open_drop: false,
            dropping: sc.dropping,
            move_cands: None,
            part_flags: sc.part_flags,
            unwinds,
            ent_seq: 0,
            pads: sc.pads,
            pending_pads: sc.pending_pads,
            unwind_override: None,
            arg_ents: sc.arg_ents,
            become_call: None,
            cur_call: None,
            promote_base: false,
            or_roots: None,
            or_alias: sc.or_alias,
            callee_nounwind: false,
            edition: 2024,
            tail_level: None,
            term_block: false,
            level_stack: sc.level_stack,
            nounwind: false,
            c_abi: false,
            terminate: [None; 2],
            coro,
            dest: None,
            sc_dest: None,
            sret_dst: None,
            sc_call_dst: None,
            built_args: sc.built_args,
            inline_frames: [InlineFrame::EMPTY; 5],
            inline_depth: 0,
            inline_root_user,
            fr_top,
        }
    }

    fn rollback_mod(m: &mut ModuleBuf, saved: (usize, usize, u64)) {
        m.block_first_op.as_mut_slice()[saved.1..m.n_blocks].fill(0);
        (m.n_ops, m.n_blocks, m.bound_words) = saved;
    }

    /// Lowers instance `key` into function `fid`; retries with colouring (`colour.rs`) if `far >= COLOUR_MIN`.
    pub fn lower_key(cx: &mut Cx<'a>, m: &mut ModuleBuf, key: &Key, fid: FuncId) -> R<()> {
        struct FarPeakGuard<'b, 'a>(&'b mut Cx<'a>, u32);
        impl Drop for FarPeakGuard<'_, '_> {
            fn drop(&mut self) {
                self.0.far_peak = self.1;
            }
        }
        let saved = (m.n_ops, m.n_blocks, m.bound_words);
        let (r, far) = {
            let far0 = std::mem::take(&mut cx.far_peak);
            let g = FarPeakGuard(cx, far0);
            let r = Self::with_far_retry(g.0, m, |cx, m| Self::lower_key_once(cx, m, key, fid));
            (r, g.0.far_peak)
        };
        if !(r.is_ok()
            && !cx.ceval.mode
            && !matches!(key.kind, kind::CORO | kind::CORO_SHIM | kind::CORO_MOVE | kind::CORO_MOVE_SHIM)
            && far >= crate::colour::COLOUR_MIN)
        {
            return r;
        }
        Self::rollback_mod(m, saved);
        cx.colour_retry = true;
        let rc = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Self::with_far_retry(cx, m, |cx, m| Self::lower_key_once(cx, m, key, fid))
        }));
        cx.colour_retry = false;
        match rc {
            Ok(Ok(())) => Ok(()),
            _ => {
                Self::rollback_mod(m, saved);
                Self::with_far_retry(cx, m, |cx, m| Self::lower_key_once(cx, m, key, fid))
            }
        }
    }

    /// Runs `f`, retrying once with `small_reserve` + `allow_far` if a function overflows direct slot reach.
    pub fn with_far_retry(
        cx: &mut Cx<'a>,
        m: &mut ModuleBuf,
        mut f: impl FnMut(&mut Cx<'a>, &mut ModuleBuf) -> R<()>,
    ) -> R<()> {
        let saved = (m.n_ops, m.n_blocks, m.bound_words);
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(cx, m))) {
            Ok(r) => r,
            Err(p) => {
                let out_of_reach = p
                    .downcast_ref::<String>()
                    .map(String::as_str)
                    .or_else(|| p.downcast_ref::<&str>().copied())
                    .is_some_and(|s| s.contains("out of direct reach"));
                if !out_of_reach || cx.small_reserve > 0 {
                    std::panic::resume_unwind(p);
                }
                Self::rollback_mod(m, saved);
                // Must not outlive the retry even on panic.
                cx.small_reserve = 3584 - concorde_codegen::far::SCRATCH;
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(cx, m)));
                cx.small_reserve = 0;
                r.unwrap_or_else(|p| std::panic::resume_unwind(p))
            }
        }
    }

    fn lower_key_once(cx: &mut Cx<'a>, m: &mut ModuleBuf, key: &Key, fid: FuncId) -> R<()> {
        Self::lower_key_kind(cx, m, key, fid).map_err(|e| {
            // The generic arguments go into the message (the stub names the def only).
            if key.kind == kind::ANON_CONST || key.args.is_empty() {
                return e;
            }
            let a: Vec<String> = key.args.iter().map(|&x| cx.show(x)).collect();
            let via = if cx.key_has_infer(key) {
                let tag = cx.infer_tag(key);
                cx.sh
                    .infer_origin
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(&tag)
                    .map(|s| format!(" [via {s}]"))
                    .unwrap_or_default()
            } else {
                String::new()
            };
            format!("{e} (instance <{}>){via}", a.join(", "))
        })
    }

    fn lower_key_kind(cx: &mut Cx<'a>, m: &mut ModuleBuf, key: &Key, fid: FuncId) -> R<()> {
        // Per function; a const evaluated meanwhile lowers its own and restores this one's even on panic unwind
        // (e.g. `ceval::with_scratch_mod` catching a scratch-buffer capacity panic and retrying at a larger scale).
        struct KeyKindGuard<'b, 'a> {
            cx: &'b mut Cx<'a>,
            ovf: bool,
            inh_ctx: bool,
            cur_key_tag: (u8, u32, u64),
            cur_has_infer: bool,
        }
        impl Drop for KeyKindGuard<'_, '_> {
            fn drop(&mut self) {
                self.cx.ovf = self.ovf;
                self.cx.inh_ctx = self.inh_ctx;
                self.cx.cur_key_tag = self.cur_key_tag;
                self.cx.cur_has_infer = self.cur_has_infer;
            }
        }
        let (ovf, inh_ctx, cur_key_tag, cur_has_infer) = (cx.ovf, cx.inh_ctx, cx.cur_key_tag, cx.cur_has_infer);
        let g = KeyKindGuard { cx, ovf, inh_ctx, cur_key_tag, cur_has_infer };
        g.cx.ovf = true;
        g.cx.ovf = g.cx.overflow_checks(key);
        g.cx.inh_ctx = g.cx.inherit_ctx(key);
        let has_infer = g.cx.key_has_infer(key);
        g.cx.cur_key_tag = if has_infer { g.cx.infer_tag(key) } else { (key.kind, key.def, 0) };
        g.cx.cur_has_infer = has_infer;
        Self::lower_key_dispatch(g.cx, m, key.clone(), fid)
    }

    fn lower_key_dispatch(cx: &mut Cx<'a>, m: &mut ModuleBuf, key: Key, fid: FuncId) -> R<()> {
        if !cx.ceval.mode && cx.opt_policy().mid_opt.any() && key.kind == kind::ITEM {
            let mut hints = 0u8;
            if cx.item_attr(key.def, "inline_always") {
                hints |= concorde_codegen::ir::FN_HINT_INLINE_ALWAYS | concorde_codegen::ir::FN_HINT_INLINE;
            } else if cx.item_attr(key.def, "inline_never") {
                hints |= concorde_codegen::ir::FN_HINT_INLINE_NEVER;
            } else if cx.item_attr(key.def, "inline") {
                hints |= concorde_codegen::ir::FN_HINT_INLINE;
            }
            if cx.item_attr(key.def, "cold") || crate::merge::is_cold_def_path(cx.path_str(key.def)) {
                hints |= concorde_codegen::ir::FN_HINT_COLD;
            }
            if hints != 0 {
                m.set_fn_hint(fid.0, hints);
            }
        }
        match key.kind {
            kind::ITEM => Fx::lower_item(cx, m, key, fid),
            kind::CLOSURE => Fx::lower_closure(cx, m, key, fid),
            kind::DROP => Fx::lower_drop_glue(cx, m, key, fid),
            kind::CTOR => Fx::lower_ctor(cx, m, key, fid),
            kind::ONCE => Fx::lower_once_shim(cx, m, key, fid),
            kind::ANON_CONST => Fx::lower_anon_const(cx, m, key, fid),
            kind::REIFY => Fx::lower_reify_shim(cx, m, key, fid),
            kind::TRACK => Fx::lower_track_shim(cx, m, key, fid),
            kind::VSHIM => Fx::lower_vtable_shim(cx, m, key, fid),
            kind::VIRT => Fx::lower_virtual_shim(cx, m, key, fid),
            kind::CORO => Fx::lower_coro(cx, m, key, fid),
            kind::CORO_SHIM | kind::CORO_MOVE_SHIM => Fx::lower_coro_shim(cx, m, key, fid),
            kind::CORO_MOVE => Fx::lower_coro_move(cx, m, key, fid),
            k => Err(format!("unknown instance kind {k}")),
        }
    }

    /// Starts the real body: `Br init` ends the entry run (prologue and parameters; the init block, emitted by
    /// `finish`, zeroes the drop flags and jumps to the body), then the body block begins.
    pub fn begin_body(&mut self) {
        self.b.br(self.init_blk);
        self.b.place(self.body_blk);
    }

    /// Ends the function: the panic blocks of checks, the landing pads, then the zeroing of drop flags in the init
    /// block, which jumps back to the body.
    pub fn finish(mut self) -> R<()> {
        self.b.trap();
        self.b.block();
        if self.in_coro() {
            self.coro_dispatch()?;
        }
        self.emit_panics()?;
        self.emit_pads()?;
        self.b.place(self.init_blk);
        if let Some(c) = self.coro.as_mut() {
            c.flag_slots = self.flags.clone();
        }
        if !self.flags.is_empty() {
            let z = self.b.konst_new(TY_I8, 0);
            for i in 0..self.flags.len() {
                let f = self.flags[i];
                self.b.copy(TY_I8, f, z);
            }
        }
        self.b.br(self.body_blk);
        self.b.block();
        self.cx.far_peak = self.cx.far_peak.max(self.far_size);
        let far_base = if self.far_size > 0 {
            let base = self.b.slot_bytes_untracked(self.far_size.max(32), self.far_align);
            for &i in &self.far_ops {
                self.b.m.ops.as_mut_slice()[i].a += base;
            }
            if self.b.is_recording_frame_objs() {
                for &(o, sz) in &self.far_objs {
                    self.b.push_frame_obj(base + o, sz);
                }
            }
            base
        } else {
            0
        };
        if self.huge_size > 0 {
            self.b.discard_frame_objs();
            let base = self.b.reserve_huge(self.huge_size, self.huge_align);
            for &i in &self.huge_ops {
                let op = &mut self.b.m.ops.as_mut_slice()[i];
                op.a = u32::try_from(base + op.a as u64).map_err(|_| "a frame address past 4 GiB")?;
            }
        }
        if self.colouring() {
            self.b.discard_frame_objs();
            self.colour_finish()?;
        } else if self.coro.is_some() {
            self.b.discard_frame_objs();
            self.coro_finish()?;
        } else if !self.cx.ceval.mode && !self.b.needs_far() {
            let policy = self.cx.opt_policy();
            if policy.peephole {
                let fn_start = self.b.first_op();
                if policy.peephole_unlimited
                    || self.b.m.n_ops.saturating_sub(fn_start) <= crate::peephole::NORMAL_MAX_OPS
                {
                    // Defer peephole to parallel post-reachability (`worklist/names.rs` -> `optimize_and_prune_reachable`)
                    // after `self.b.finish()` so dead unreached functions pay 0 ms and `x19..x22` pinning sees final frames.
                    // `d = 2` certifies zero `Base::Far`/`Base::Huge` objects; `d = 0x8000_0000 | (align_log2 << 24) | far_base`
                    // certifies a contiguous `Base::Far` block at `[far_base, frame)` that can slide down after scalar compaction.
                    let tag = if self.huge_size > 0 {
                        1
                    } else if self.far_size == 0 {
                        2
                    } else if far_base > 0
                        && far_base < 65536
                        && self.far_align <= 64
                        && self.far_align.is_power_of_two()
                    {
                        crate::peephole::COMPACT_FAR_BIT | ((self.far_align.trailing_zeros() & 7) << 24) | far_base
                    } else {
                        1
                    };
                    self.b.m.ops.as_mut_slice()[fn_start].d = tag;
                }
            }
        }
        self.return_scratch();
        self.b.finish();
        Ok(())
    }

    /// Returns this function's reusable collections back to `self.cx.fx_scratch` for subsequent functions on this shard.
    pub fn return_scratch(&mut self) {
        macro_rules! take_all {
            ($($f:ident),*) => {
                FxScratch {
                    scopes: std::mem::take(&mut self.scopes),
                    free_scopes: std::mem::take(&mut self.free_scopes),
                    $($f: std::mem::take(&mut self.$f),)*
                }
            };
        }
        let mut sc = for_scratch_fields!(take_all);
        sc.clear_for_reuse();
        self.cx.fx_scratch = Some(sc);
    }

    /// Branches to `blk` and continues in a fresh (so far unreachable) block.
    pub fn goto(&mut self, blk: Block) {
        self.b.br(blk);
        self.b.block();
    }

    /// Falls through into `blk` (ends the current block with a jump) and makes it current.
    pub fn enter(&mut self, blk: Block) {
        self.b.br(blk);
        self.b.place(blk);
    }

    /// `if c goto t else goto f`; the current block ends and a fresh one starts.
    pub fn branch(&mut self, c: Slot, t: Block, f: Block) {
        self.b.jmp_nz(c, t);
        self.b.br(f);
        self.b.block();
    }

    pub fn flag_slot(&mut self) -> Slot {
        let s = self.b.slot(TY_I8);
        self.flags.push(s);
        s
    }

    pub fn push_scope(&mut self) {
        self.level_stack.push(self.tail_level.take());
        let mut s = self.free_scopes.pop().unwrap_or_default();
        s.clear();
        self.scopes.push(s);
    }

    /// Pops the innermost scope, dropping its locals (reverse order) on the fallthrough path. They stay entries while
    /// they are dropped, so a panic in one drop still drops the others (each drop clears its flag first).
    pub fn pop_scope(&mut self) -> R<()> {
        if let Some(last) = self.scopes.last()
            && !last.is_empty()
        {
            let ents = last.clone();
            self.drop_in_order(ents.iter().rev().copied())?;
        }
        self.pop_scope_quiet();
        Ok(())
    }

    /// Drops `ents` in this order. Each stays an entry until it is dropped (a panic in one drop still drops the ones
    /// after it), and is no entry of the landing pads of the drops after it (its flag is cleared anyway): rustc's drop
    /// of a place unwinds to the drops that come after it.
    pub fn drop_in_order(&mut self, ents: impl IntoIterator<Item = DropEnt>) -> R<()> {
        let mark = self.dropping.len();
        for e in ents {
            self.drop_ent(e)?;
            self.dropping.push(e.seq);
        }
        self.dropping.truncate(mark);
        Ok(())
    }

    fn pop_scope_inner(&mut self, end_ents: bool) {
        self.tail_level = self.level_stack.pop().flatten();
        if let Some(mut ents) = self.scopes.pop() {
            if self.coro.is_some() {
                self.coro_scope_end(self.scopes.len(), if end_ents { &ents } else { &[] });
            }
            if self.free_scopes.len() < FxScratch::MAX_FREE_SCOPES {
                ents.clear();
                self.free_scopes.push(ents);
            }
        }
    }

    /// Pops the innermost scope without dropping anything, recycling its `Vec` into `free_scopes`.
    pub fn pop_scope_quiet(&mut self) {
        self.pop_scope_inner(true);
    }

    /// Pops a synthetic drop-ladder scope (`drop_fields`, `drop_elems`) without ending the dropped place's storage.
    pub fn pop_drop_scope(&mut self) {
        self.pop_scope_inner(false);
    }

    /// A loop (or labeled block) context starting now.
    pub fn loop_cx(
        &self,
        label: u32,
        brk: Block,
        cont: Option<Block>,
        res: Option<Pl>,
        depth: usize,
        node: u32,
    ) -> LoopCx {
        LoopCx { label, brk, cont, res, depth, node, marks: (self.temps.len(), self.arg_ents.len()) }
    }

    /// Imports an unprefixed C / runtime symbol using the active target's object symbol prefix (`"_"` on Mach-O, `""` on ELF).
    #[inline]
    pub(crate) fn import_c(&mut self, sym: &str) -> concorde_codegen::ir::Import {
        self.cx.import_c(self.b.m, sym)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fx_scratch_clear_for_reuse_clears_all_collections_and_retains_capacity() {
        let mut sc = FxScratch::default();
        sc.clear_for_reuse();
        assert_eq!(sc.scopes.len(), 1);
        assert!(sc.scopes[0].is_empty());

        let pl = Pl { b: Base::Fr(16), off: 0, meta: None };
        let de = DropEnt { pl, ty: 1, flag: 8, seq: 1, depth: 0 };
        sc.locals.insert(1, (pl, 2));
        sc.lflag.insert(1, 8);
        sc.temps.push(de);
        sc.or_sel.insert(3, 12);
        sc.or_force.insert(4, 16);
        sc.guard_ptrs.insert(5, 20);
        sc.guard_aliased.push(6);
        sc.guard_refs.push(7);
        sc.cap_ents.push((8, vec![1], 24));
        sc.scopes[0].push(de);
        sc.scopes.push(vec![de]);
        sc.scopes.push(vec![de, de]);
        sc.flags.push(32);
        sc.far_ops.push(4);
        sc.far_objs.push((16, 32));
        sc.huge_ops.push(5);
        sc.tmemo.insert(10, 11);
        sc.temp_moved.insert(8, vec![(0, 4)]);
        sc.box_temps.push((Base::Fr(16), pl, 8));
        sc.fields_only.push(8);
        sc.open_temps.push(8);
        sc.dropping.push(1);
        sc.part_flags.insert(8, vec![(vec![0], 9)]);
        sc.pads.insert(vec![1], Block(2));
        sc.pending_pads.push((Block(2), vec![de]));
        sc.arg_ents.push(de);
        sc.or_alias.insert(12, 13);
        sc.level_stack.push(Some(1));
        sc.built_args.push(pl);

        let locals_cap = sc.locals.capacity();
        let flags_cap = sc.flags.capacity();
        sc.clear_for_reuse();

        assert!(sc.locals.is_empty() && sc.locals.capacity() >= locals_cap);
        assert!(sc.lflag.is_empty() && sc.temps.is_empty() && sc.or_sel.is_empty() && sc.or_force.is_empty());
        assert!(sc.guard_ptrs.is_empty() && sc.guard_aliased.is_empty() && sc.guard_refs.is_empty());
        assert!(sc.cap_ents.is_empty() && sc.loops.is_empty() && sc.panics.is_empty());
        assert!(sc.flags.is_empty() && sc.flags.capacity() >= flags_cap);
        assert!(sc.far_ops.is_empty() && sc.far_objs.is_empty() && sc.huge_ops.is_empty() && sc.tmemo.is_empty());
        assert!(sc.temp_moved.is_empty() && sc.box_temps.is_empty() && sc.fields_only.is_empty());
        assert!(sc.open_temps.is_empty() && sc.dropping.is_empty() && sc.part_flags.is_empty());
        assert!(sc.pads.is_empty() && sc.pending_pads.is_empty() && sc.arg_ents.is_empty());
        assert!(sc.or_alias.is_empty() && sc.level_stack.is_empty() && sc.built_args.is_empty());
        assert_eq!(sc.scopes.len(), 1);
        assert!(sc.scopes[0].is_empty());
        assert_eq!(sc.free_scopes.len(), 2, "extra inner scopes must recycle into free_scopes");
        assert!(sc.free_scopes.iter().all(|v| v.is_empty()));
    }
}
