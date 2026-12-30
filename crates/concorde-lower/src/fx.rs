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

/// What the place being lowered is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Under {
    /// It is read or written.
    Value,
    /// It is the operand of this `&` expression.
    Ref(u32),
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

/// Reusable per-inline-depth scratch collections pooled inside [`FxScratch`] so AST-inlined callees pay zero
/// `FxMap`/`Vec` heap allocations per call site across `locals`, `args`, `tmemo`, `lflag`, and `loops`.
#[derive(Default)]
pub struct InlineScratch {
    pub locals: FxMap<u32, (Pl, u32)>,
    pub args: Vec<u32>,
    pub tmemo: FxMap<u32, u32>,
    pub lflag: FxMap<u32, Slot>,
    pub loops: Vec<LoopCx>,
}

impl InlineScratch {
    pub fn clear(&mut self) {
        self.locals.clear();
        self.args.clear();
        self.tmemo.clear();
        self.lflag.clear();
        self.loops.clear();
    }
}

/// Unwind action for an in-place `DropAndReplace` assignment (`*ptr = new_val`): if dropping the old value in-place
/// at `dst` panics, writes `src` (`new_val`) into `dst` before outer cleanups run (preserving `Pin` address invariants
/// and avoiding double-drops).
pub struct ReplaceCleanup {
    pub dst: Pl,
    pub src: Pl,
    pub size: u32,
    pub set_flag: Option<Slot>,
    pub clear_flags: Vec<Slot>,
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
    pub over_align_masks: Vec<(u32, Option<Slot>, Slot)>,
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
    pub replace_pads: FxMap<u32, ReplaceCleanup>,
    pub pad_live_buf: Vec<(u32, DropEnt)>,
    pub pad_key_buf: Vec<u32>,
    pub arg_ents: Vec<DropEnt>,
    pub or_alias: FxMap<u32, u32>,
    pub level_stack: Vec<Option<u32>>,
    pub built_args: Vec<Pl>,
    pub inline_scratch: [InlineScratch; 5],
}

macro_rules! for_scratch_fields {
    ($m:ident) => {
        $m!(
            locals, lflag, temps, or_sel, or_force, guard_ptrs, guard_aliased, guard_refs, cap_ents,
            loops, flags, panics, far_ops, far_objs, over_align_masks, huge_ops, tmemo, temp_moved, box_temps,
            fields_only,
            open_temps, dropping, part_flags, pads, pending_pads, replace_pads, pad_live_buf, pad_key_buf, arg_ents, or_alias, level_stack,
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
        for isc in &mut self.inline_scratch {
            isc.clear();
        }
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
    pub place_ext: Under,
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
    /// Op index of `begin_body`'s `OP_BR init_blk` (patched to `OP_NOP` in `finish` when `flags` is empty).
    pub init_br_op: usize,
    /// Op index of `init_blk`'s trailing `OP_BR body_blk` (patched by `coro_patch`
    /// when unsaved `align > 16` locals exist).
    pub init_end_br: usize,
    pub panics: Vec<crate::panic::PanicSite>,
    pub caller_loc: Option<Slot>,
    pub site: u32,
    pub site_tok: Option<u32>,
    pub far_size: u32,
    pub far_align: u32,
    pub far_ops: Vec<usize>,
    pub far_objs: Vec<(u32, u32)>,
    /// Per-distinct-`align` (`align > 16`) mask constant slots `(align, add_k, mask_k)`
    /// materialized once in `init_blk`.
    pub over_align_masks: Vec<(u32, Option<Slot>, Slot)>,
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
    pub replace_pads: FxMap<u32, ReplaceCleanup>,
    pub pad_live_buf: Vec<(u32, DropEnt)>,
    pub pad_key_buf: Vec<u32>,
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
    /// Optimizing: words that cannot be 0 are marked (`nonnull.rs`).
    pub nonnull: bool,
    /// Bitmask of incoming parameter indices whose unsubstituted signature type mentions a `ShapeKey`-erased
    /// generic parameter (`poly_mask != 0`); those params skip `param_noalias`/`param_readonly` stamping.
    pub poly_erased_params: u64,
    /// Named-local tail NRVO target `(pat_node, dst_place)` armed by `block_expr` for a single simple `let`.
    pub nrvo_local: Option<(u32, Pl)>,
    pub built_args: Vec<Pl>,
    pub inline_scratch: [InlineScratch; 5],
    pub inline_frames: [InlineFrame; 5],
    pub inline_depth: u8,
    pub inline_root_user: bool,
    /// High-water mark of `Base::Fr` slot offsets (`place.rs` promotes 17..=32 B SROA while `< 2048`).
    pub(crate) fr_top: u32,
}

/// Outgoing stack-argument reservation (bytes) at the bottom of each frame.
/// AArch64 has 8 GPR arg regs (`192 B` covers 32 args); `x86_64` has 6 GPR arg regs so 32-arg SIMD constructors
/// (e.g. `_mm256_setr_epi8` + `sret` = 27 stack args = `216 B`) fit cleanly inside `256 B` (32 stack args = 38
/// total GPR args) while keeping `-O0` recursive frames lean and expanding `small_reserve` (`3584 B`) right up to
/// ARM64's `3648 B`. Keeping `192 B` on AArch64 keeps host frames bit-identical.
pub const OUT_ARGS: u32 = 192;
pub const OUT_ARGS_X86: u32 = 256;

#[inline]
pub const fn out_args_for(is_x86: bool) -> u32 {
    if is_x86 { OUT_ARGS_X86 } else { OUT_ARGS }
}

/// Active outgoing stack-argument reservation for the function currently being lowered, honoring any dynamic
/// `cx.out_args_override` established by [`Fx::with_far_retry`].
#[inline]
pub fn effective_out_args(cx: &Cx<'_>) -> u32 {
    out_args_for(cx.target.arch == concorde_load::Arch::X86_64).max(cx.out_args_override)
}

/// Maximum dynamic outgoing stack-argument reservation permitted on retry (`3072 B` = 384 stack args, keeping at
/// least `~768 B` of direct byte-reach space below `4096` for `far::SCRATCH` and small scalars).
pub const MAX_OUT_ARGS: u32 = 3072;

fn parse_needed_out_args(msg: &str) -> Option<u32> {
    if let Some(rest) = msg.strip_prefix("call needs ")
        && let Some((num, _)) = rest.split_once(" B of outgoing stack arguments")
    {
        return num.trim().parse::<u32>().ok();
    }
    if let Some(rest) = msg.strip_prefix("variadic call needs more than the ")
        && let Some((num, _)) = rest.split_once(" B reserved")
    {
        return num.trim().parse::<u32>().ok().map(|cur| cur.saturating_mul(2));
    }
    None
}

impl<'c, 'a, 'm> Fx<'c, 'a, 'm> {
    pub fn new(
        cx: &'c mut Cx<'a>,
        m: &'m mut ModuleBuf,
        fid: FuncId,
        tb: std::sync::Arc<TypedBody>,
        args: Vec<u32>,
    ) -> Self {
        let out_args = effective_out_args(cx);
        let mut b = FuncBuilder::new(m, fid, out_args);
        let nonnull = !cx.ceval.mode && cx.opt_policy().mid_opt.any();
        if nonnull {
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
            place_ext: Under::Value,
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
            init_br_op: 0,
            init_end_br: 0,
            panics: sc.panics,
            caller_loc: None,
            site: u32::MAX,
            site_tok: None,
            far_size: 0,
            far_align: 16,
            far_ops: sc.far_ops,
            far_objs: sc.far_objs,
            over_align_masks: sc.over_align_masks,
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
            replace_pads: sc.replace_pads,
            pad_live_buf: sc.pad_live_buf,
            pad_key_buf: sc.pad_key_buf,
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
            nonnull,
            poly_erased_params: 0,
            nrvo_local: None,
            built_args: sc.built_args,
            inline_scratch: sc.inline_scratch,
            inline_frames: [InlineFrame::EMPTY; 5],
            inline_depth: 0,
            inline_root_user,
            fr_top,
        }
    }

    fn rollback_mod(m: &mut ModuleBuf, saved: (usize, usize, u64, usize), fid: Option<FuncId>) {
        m.block_first_op.as_mut_slice()[saved.1..m.n_blocks].fill(0);
        (m.n_ops, m.n_blocks, m.bound_words) = (saved.0, saved.1, saved.2);
        m.frame_objs.truncate(saved.3);
        while m.virt_call_sites.last().is_some_and(|&(idx, _, _)| idx >= saved.0 as u32) {
            m.virt_call_sites.pop();
        }
        if let Some(f) = fid
            && let Some(slot) = m.func_frame_objs.get_mut(f.0 as usize)
        {
            *slot = (0, 0, 0);
        }
    }

    /// Lowers instance `key` into function `fid`; retries with colouring (`colour.rs`) if `far >= COLOUR_MIN`.
    pub fn lower_key(cx: &mut Cx<'a>, m: &mut ModuleBuf, key: &Key, fid: FuncId) -> R<()> {
        struct FarPeakGuard<'b, 'a>(&'b mut Cx<'a>, u32);
        impl Drop for FarPeakGuard<'_, '_> {
            fn drop(&mut self) {
                self.0.far_peak = self.1;
            }
        }
        let saved = (m.n_ops, m.n_blocks, m.bound_words, m.frame_objs.len());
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
        Self::rollback_mod(m, saved, Some(fid));
        cx.colour_retry = true;
        let rc = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Self::with_far_retry(cx, m, |cx, m| Self::lower_key_once(cx, m, key, fid))
        }));
        cx.colour_retry = false;
        match rc {
            Ok(Ok(())) => Ok(()),
            _ => {
                Self::rollback_mod(m, saved, Some(fid));
                Self::with_far_retry(cx, m, |cx, m| Self::lower_key_once(cx, m, key, fid))
            }
        }
    }

    /// Runs `f`, retrying cleanly when a function overflows direct slot reach (`small_reserve` + `allow_far`)
    /// or needs more than the default outgoing stack-argument reservation (`out_args_override`, up to `MAX_OUT_ARGS`).
    pub fn with_far_retry(
        cx: &mut Cx<'a>,
        m: &mut ModuleBuf,
        mut f: impl FnMut(&mut Cx<'a>, &mut ModuleBuf) -> R<()>,
    ) -> R<()> {
        let saved = (m.n_ops, m.n_blocks, m.bound_words, m.frame_objs.len());
        let (prev_reserve, prev_out_args) = (cx.small_reserve, cx.out_args_override);
        for _attempt in 0..4 {
            cx.did_far_frame_objs = None;
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(cx, m))) {
                Ok(res) => {
                    let stashed = cx.did_far_frame_objs.take();
                    cx.small_reserve = prev_reserve;
                    cx.out_args_override = prev_out_args;
                    if res.is_ok()
                        && let Some((fid, fn_start, objs)) = stashed
                    {
                        commit_did_far_frame_objs(m, fid, fn_start, &objs);
                    }
                    return res;
                }
                Err(p) => {
                    let msg = p
                        .downcast_ref::<String>()
                        .map(String::as_str)
                        .or_else(|| p.downcast_ref::<&str>().copied());
                    let is_out_of_reach = msg.is_some_and(|s| s.contains("out of direct reach"));
                    let needed_out = msg.and_then(parse_needed_out_args);
                    let cur_out = effective_out_args(cx);
                    if let Some(need) = needed_out
                        && need > cur_out
                        && need <= MAX_OUT_ARGS
                    {
                        Self::rollback_mod(m, saved, None);
                        let grown = need.next_multiple_of(64).min(MAX_OUT_ARGS);
                        cx.out_args_override = grown;
                        if cx.small_reserve > 0 {
                            cx.small_reserve = (4096u32.saturating_sub(grown))
                                .saturating_sub(concorde_codegen::far::SCRATCH);
                        }
                        continue;
                    }
                    if is_out_of_reach && cx.small_reserve == 0 {
                        Self::rollback_mod(m, saved, None);
                        // Size `small_reserve` right up to the 4 KiB byte-reach ceiling for the active target ABI
                        // (`3648 B` on ARM64 with `OUT_ARGS = 192`, `3584 B` on x86_64 with `OUT_ARGS_X86 = 256`).
                        cx.small_reserve = (4096u32.saturating_sub(cur_out))
                            .saturating_sub(concorde_codegen::far::SCRATCH);
                        continue;
                    }
                    cx.small_reserve = prev_reserve;
                    cx.out_args_override = prev_out_args;
                    cx.did_far_frame_objs = None;
                    std::panic::resume_unwind(p);
                }
            }
        }
        cx.small_reserve = prev_reserve;
        cx.out_args_override = prev_out_args;
        cx.did_far_frame_objs = None;
        Err("function exceeded far/outgoing-argument retry limit".into())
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
        if !cx.ceval.mode && cx.opt_policy().mid_opt.any() {
            match key.kind {
                kind::ITEM => {
                    use crate::shared::ab;
                    let hb = cx.header_bits(key.def);
                    let mut hints = 0u8;
                    if (hb & ab::H_INLINE_ALWAYS) != 0 {
                        hints |= concorde_codegen::ir::FN_HINT_INLINE_ALWAYS | concorde_codegen::ir::FN_HINT_INLINE;
                    } else if (hb & ab::H_INLINE_NEVER) != 0 {
                        hints |= concorde_codegen::ir::FN_HINT_INLINE_NEVER;
                    } else if (hb & ab::H_INLINE) != 0 {
                        hints |= concorde_codegen::ir::FN_HINT_INLINE;
                    }
                    if (hb & ab::H_COLD) != 0 || crate::merge::is_cold_def_path(cx.path_str(key.def)) {
                        hints |= concorde_codegen::ir::FN_HINT_COLD;
                    }
                    if hints != 0 {
                        m.set_fn_hint(fid.0, hints);
                    }
                }
                kind::CTOR | kind::ONCE | kind::REIFY | kind::TRACK | kind::ABI_SHIM | kind::CLOSURE => {
                    m.set_fn_hint(fid.0, concorde_codegen::ir::FN_HINT_INLINE);
                }
                _ => {}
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
            kind::ABI_SHIM => Fx::lower_abi_shim(cx, m, key, fid),
            kind::CORO => Fx::lower_coro(cx, m, key, fid),
            kind::CORO_SHIM | kind::CORO_MOVE_SHIM => Fx::lower_coro_shim(cx, m, key, fid),
            kind::CORO_MOVE => Fx::lower_coro_move(cx, m, key, fid),
            k => Err(format!("unknown instance kind {k}")),
        }
    }

    /// Starts the real body: `Br init` ends the entry run (prologue and parameters; the init block, emitted by
    /// `finish`, zeroes the drop flags and jumps to the body — elided to `OP_NOP` when `flags` is empty), then the
    /// body block begins.
    pub fn begin_body(&mut self) {
        self.init_br_op = self.b.m.n_ops;
        self.b.br(self.init_blk);
        self.b.place(self.body_blk);
    }

    /// Emits dynamic alignment `ptr = (frameaddr(raw_off) + (align - 1)) & !(align - 1)` inline at allocation for an
    /// over-aligned (`align > 16`) non-coroutine stack local so dead branches never pin `StackAddr`s in `init_blk`.
    pub(crate) fn emit_over_aligned_inline(&mut self, ptr_slot: Slot, raw_off: u32, align: u32) {
        let mask = align - 1;
        let raw_p = self.tmp(TY_PTR);
        let op_idx = self.b.m.n_ops;
        self.b.op(OP_FRAMEADDR, TY_PTR, 0, raw_p, raw_off, 0);
        self.far_ops.push(op_idx);
        let (add_k, mask_k) = match self.over_align_masks.iter().find(|&&(a, _, _)| a == align) {
            Some(&(_, ak, mk)) => (ak, mk),
            None => {
                let ak = (mask >= 4096).then(|| self.tmp(TY_I64));
                let mk = self.tmp(TY_I64);
                self.over_align_masks.push((align, ak, mk));
                (ak, mk)
            }
        };
        let sum = self.tmp(TY_I64);
        if let Some(ak) = add_k {
            self.b.bin(OP_ADD, TY_I64, sum, raw_p, ak);
        } else {
            self.b.imm(OP_ADDI, TY_I64, sum, raw_p, mask);
        }
        self.b.bin(OP_AND, TY_I64, ptr_slot, sum, mask_k);
    }

    /// Emits dynamic alignment `ptr = (frameaddr(off) + (align - 1)) & !(align - 1)` for over-aligned (`align > 16`)
    /// coroutine frame objects inside `coro_live`'s `align_blk`, reusing mask constants per distinct `align`.
    pub(crate) fn emit_over_aligned(&mut self, entries: &[(Slot, u32, u32)], record_far_ops: bool) {
        if entries.is_empty() {
            return;
        }
        let mut consts: Vec<(u32, Option<Slot>, Slot)> = Vec::new();
        for &(ptr_slot, raw_off, align) in entries {
            let mask = align - 1;
            let raw_p = self.tmp(TY_PTR);
            let op_idx = self.b.m.n_ops;
            self.b.op(OP_FRAMEADDR, TY_PTR, 0, raw_p, raw_off, 0);
            if record_far_ops {
                self.far_ops.push(op_idx);
            }
            let (add_k, mask_k) = match consts.iter().find(|&&(a, _, _)| a == align) {
                Some(&(_, ak, mk)) => (ak, mk),
                None => {
                    let ak = (mask >= 4096).then(|| self.b.konst_new(TY_I64, mask as u64));
                    let mk = self.b.konst_new(TY_I64, !(mask as u64));
                    consts.push((align, ak, mk));
                    (ak, mk)
                }
            };
            let sum = self.tmp(TY_I64);
            if let Some(ak) = add_k {
                self.b.bin(OP_ADD, TY_I64, sum, raw_p, ak);
            } else {
                self.b.imm(OP_ADDI, TY_I64, sum, raw_p, mask);
            }
            self.b.bin(OP_AND, TY_I64, ptr_slot, sum, mask_k);
        }
    }

    /// Ends the function: the panic blocks of checks, the landing pads, then the zeroing of drop flags in the init
    /// block, which jumps back to the body (elided completely when no drop flags exist on non-coro functions).
    pub fn finish(mut self) -> R<()> {
        self.b.trap();
        self.b.block();
        if self.in_coro() {
            self.coro_dispatch()?;
        }
        self.emit_panics()?;
        self.emit_pads()?;
        if self.flags.is_empty() && self.over_align_masks.is_empty() && self.coro.is_none() && self.init_br_op != 0 {
            self.b.m.ops.as_mut_slice()[self.init_br_op] =
                concorde_codegen::ir::Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };
            self.b.place(self.init_blk);
        } else {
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
            for &(align, add_k, mask_k) in &self.over_align_masks {
                let mask = (align - 1) as u64;
                if let Some(ak) = add_k {
                    self.b.konst(TY_I64, ak, mask);
                }
                self.b.konst(TY_I64, mask_k, !mask);
            }
            self.init_end_br = self.b.m.n_ops;
            self.b.br(self.body_blk);
            self.b.block();
        }
        self.cx.far_peak = self.cx.far_peak.max(self.far_size);
        let far_base = if self.far_size > 0 {
            let base = self.b.slot_bytes_untracked(self.far_size.max(32), self.far_align);
            for &i in &self.far_ops {
                self.b.m.ops.as_mut_slice()[i].a += base;
            }
            if self.b.is_recording_frame_objs() {
                let mut prev_hi = 0u32;
                for &(o, sz) in &self.far_objs {
                    debug_assert!(o >= prev_hi && o.saturating_add(sz) <= self.far_size);
                    prev_hi = o.saturating_add(sz);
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
        if !self.cx.ceval.mode && self.cx.opt_policy().mid_opt.any() {
            if self.sret.is_some() {
                self.b.m.set_fn_hint(self.b.id.0, concorde_codegen::ir::FN_HINT_SRET);
            }
            if !self.c_abi
                && self.coro.is_none()
                && self.ret_ty != 0
                && (self.cx.tkind(self.ret_ty) == concorde_ty::consts::tk::BOOL
                    || self.tl(self.ret_ty).is_ok_and(|tl| crate::nonnull::is_bool01_scalar(&tl)))
            {
                self.b.m.set_fn_hint(self.b.id.0, concorde_codegen::ir::FN_HINT_RET_BOOL);
            }
        }
        let fn_start = self.b.first_op();
        if self.colouring() {
            self.drop_virt_call_sites_from(fn_start);
            self.b.discard_frame_objs();
            self.colour_finish()?;
        } else if self.coro.is_some() {
            self.drop_virt_call_sites_from(fn_start);
            self.b.discard_frame_objs();
            self.coro_finish()?;
        } else if !self.cx.ceval.mode {
            let needs_far = self.b.needs_far();
            if !needs_far {
                let policy = self.cx.opt_policy();
                if policy.peephole {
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
            } else {
                // `b.finish()` runs `far::legalize` which inserts/shifts ops; drop recorded op indices for this fn.
                self.drop_virt_call_sites_from(fn_start);
                if self.b.is_recording_frame_objs() && self.huge_size == 0 {
                    let end = self.b.m.n_ops;
                    if end > fn_start + 1 {
                        let objs = build_did_far_frame_objs(
                            self.b.recorded_frame_objs(),
                            &self.b.m.ops.as_slice()[fn_start + 1..end],
                        );
                        if !objs.is_empty() {
                            self.cx.did_far_frame_objs = Some((self.b.id.0, fn_start, objs));
                        }
                    }
                }
            }
        }
        self.return_scratch();
        self.b.finish();
        Ok(())
    }

    #[inline]
    fn drop_virt_call_sites_from(&mut self, fn_start: usize) {
        let lo = fn_start as u32;
        while self.b.m.virt_call_sites.last().is_some_and(|&(idx, _, _)| idx >= lo) {
            self.b.m.virt_call_sites.pop();
        }
    }

    /// Returns this function's reusable collections back to `self.cx.fx_scratch` for subsequent functions on this shard.
    pub fn return_scratch(&mut self) {
        macro_rules! take_all {
            ($($f:ident),*) => {
                FxScratch {
                    scopes: std::mem::take(&mut self.scopes),
                    free_scopes: std::mem::take(&mut self.free_scopes),
                    inline_scratch: std::mem::take(&mut self.inline_scratch),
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
            let len = last.len();
            if len <= 8 {
                let mut buf = [last[0]; 8];
                buf[..len].copy_from_slice(last);
                self.drop_in_order(buf[..len].iter().rev().copied())?;
            } else {
                let ents = last.clone();
                self.drop_in_order(ents.iter().rev().copied())?;
            }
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

/// Reconstructs exact, strictly pairwise-disjoint `(offset, size)` frame objects for a `did_far == true` function
/// right before `FuncBuilder::finish` runs `far::legalize`.
///
/// `recorded_objs` (`FuncBuilder::recorded_frame_objs()`) carries every `slot`, `slot_bytes`, `pair_slot`, and
/// `push_frame_obj` (`Base::Far`) allocation so multi-word objects written field-by-field (such as `TY_I128`
/// `&str`/`&[T]` params/retvals split into two `TY_I64` ops, or `format_args!` `[Argument; N]` arrays) stay
/// intact as single objects instead of shattering into 8-byte pieces. Merging `recorded_objs` with pre-legalize
/// `pre_ops` (`OP_COPYN` and `op_accesses`) on strict overlap (`lo < cur_hi`) keeps adjacent distinct locals
/// separate while ensuring every far operand legalized by `far::legalize` into `OP_FRAMEADDR` is covered.
pub(crate) fn build_did_far_frame_objs(
    recorded_objs: &[(u32, u32)],
    pre_ops: &[concorde_codegen::ir::Op],
) -> Vec<(u32, u32)> {
    let mut ranges: Vec<(u32, u32)> = Vec::with_capacity(recorded_objs.len() + pre_ops.len().min(512));
    for &(o, sz) in recorded_objs {
        if sz > 0
            && let Some(hi) = o.checked_add(sz)
        {
            ranges.push((o, hi));
        }
    }
    for op in pre_ops {
        if op.code == OP_COPYN {
            if op.b > 0 {
                if let Some(hi) = op.d.checked_add(op.b) {
                    ranges.push((op.d, hi));
                }
                if let Some(hi) = op.a.checked_add(op.b) {
                    ranges.push((op.a, hi));
                }
            }
            continue;
        }
        let (accs, n) = crate::peephole::classify::op_accesses(op);
        for acc in &accs[..n] {
            if acc.size == 0 {
                continue;
            }
            let off = match acc.field {
                0 => op.d,
                1 => op.a,
                _ => op.b,
            };
            if let Some(hi) = off.checked_add(acc.size as u32) {
                ranges.push((off, hi));
            }
        }
    }
    if ranges.is_empty() {
        return Vec::new();
    }
    ranges.sort_unstable();
    let mut out: Vec<(u32, u32)> = Vec::with_capacity(ranges.len());
    let (mut cur_lo, mut cur_hi) = ranges[0];
    for &(lo, hi) in &ranges[1..] {
        if lo < cur_hi {
            if hi > cur_hi {
                cur_hi = hi;
            }
        } else {
            out.push((cur_lo, cur_hi - cur_lo));
            cur_lo = lo;
            cur_hi = hi;
        }
    }
    out.push((cur_lo, cur_hi - cur_lo));
    out
}

/// Validates `objs` against the final post-`FuncBuilder::finish` prologue frame size and installs them on `m`.
fn commit_did_far_frame_objs(m: &mut ModuleBuf, fid: u32, fn_start: usize, objs: &[(u32, u32)]) {
    let Some(pro) = m.ops.as_slice().get(fn_start).copied() else {
        return;
    };
    if pro.code != OP_PROLOGUE || pro.ty != TY_I64 {
        return;
    }
    let pro_sub = (pro.flags & 7) as u8;
    let rec_frame: u64 = match pro_sub {
        0 => pro.a as u64,
        1 => (pro.a as u64) | ((pro.b as u64) << 32),
        _ => return,
    };
    if rec_frame == 0 || rec_frame >= (1 << 24) {
        return;
    }
    if m.func_frame_objs.get(fid as usize).is_some_and(|x| x.1 > 0) {
        return;
    }
    let mut prev_hi = 0u64;
    for &(o, sz) in objs {
        let lo = o as u64;
        let hi = lo + sz as u64;
        if sz == 0 || lo < prev_hi || hi > rec_frame {
            return;
        }
        prev_hi = hi;
    }
    m.set_func_frame_objs(fid, objs, rec_frame as u32);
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
        sc.pad_live_buf.push((0, de));
        sc.pad_key_buf.push(1);
        sc.arg_ents.push(de);
        sc.or_alias.insert(12, 13);
        sc.level_stack.push(Some(1));
        sc.built_args.push(pl);
        sc.inline_scratch[0].locals.insert(1, (pl, 2));
        sc.inline_scratch[0].args.push(42);
        sc.inline_scratch[0].tmemo.insert(1, 2);
        sc.inline_scratch[0].lflag.insert(1, 8);

        let locals_cap = sc.locals.capacity();
        let flags_cap = sc.flags.capacity();
        let ilocals_cap = sc.inline_scratch[0].locals.capacity();
        let iargs_cap = sc.inline_scratch[0].args.capacity();
        sc.clear_for_reuse();

        assert!(sc.locals.is_empty() && sc.locals.capacity() >= locals_cap);
        assert!(sc.inline_scratch[0].locals.is_empty() && sc.inline_scratch[0].locals.capacity() >= ilocals_cap);
        assert!(sc.inline_scratch[0].args.is_empty() && sc.inline_scratch[0].args.capacity() >= iargs_cap);
        assert!(sc.inline_scratch[0].tmemo.is_empty() && sc.inline_scratch[0].lflag.is_empty());
        assert!(sc.lflag.is_empty() && sc.temps.is_empty() && sc.or_sel.is_empty() && sc.or_force.is_empty());
        assert!(sc.guard_ptrs.is_empty() && sc.guard_aliased.is_empty() && sc.guard_refs.is_empty());
        assert!(sc.cap_ents.is_empty() && sc.loops.is_empty() && sc.panics.is_empty());
        assert!(sc.flags.is_empty() && sc.flags.capacity() >= flags_cap);
        assert!(sc.far_ops.is_empty() && sc.far_objs.is_empty() && sc.huge_ops.is_empty() && sc.tmemo.is_empty());
        assert!(sc.temp_moved.is_empty() && sc.box_temps.is_empty() && sc.fields_only.is_empty());
        assert!(sc.open_temps.is_empty() && sc.dropping.is_empty() && sc.part_flags.is_empty());
        assert!(sc.pads.is_empty() && sc.pending_pads.is_empty() && sc.arg_ents.is_empty());
        assert!(sc.pad_live_buf.is_empty() && sc.pad_key_buf.is_empty());
        assert!(sc.or_alias.is_empty() && sc.level_stack.is_empty() && sc.built_args.is_empty());
        assert_eq!(sc.scopes.len(), 1);
        assert!(sc.scopes[0].is_empty());
        assert_eq!(sc.free_scopes.len(), 2, "extra inner scopes must recycle into free_scopes");
        assert!(sc.free_scopes.iter().all(|v| v.is_empty()));
    }

    #[test]
    fn did_far_frame_objs_reconstructs_disjoint_objects_and_commits_exact_rec_frame() {
        use concorde_codegen::ir::{Caps, Op};
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 8 }).unwrap();
        m.record_frame_objs = true;
        let fid = m.declare_func();
        let mut b = FuncBuilder::new(&mut m, fid, OUT_ARGS);
        let small_reserve = (4096 - OUT_ARGS).saturating_sub(concorde_codegen::far::SCRATCH);
        assert_eq!(small_reserve, 3648);
        b.allow_far();
        b.reserve_small(small_reserve);

        // `TY_I128` param (split into two 8 B `OP_PARAM(TY_I64)` ops — e.g. `&str` passed to `format_args!`),
        // direct 32 B `slot_bytes` written field-by-field (`off+0, +8, +16, +24`), two adjacent 16 B structs,
        // a far scalar, a far `pair_slot` overflow pair, and two adjacent `Base::Far` structs.
        let str_param = b.params(&[TY_I128])[0];
        let fmt_args = b.slot_bytes(32, 8);
        let s1 = b.slot_bytes(16, 8);
        let s2 = b.slot_bytes(16, 8);
        assert_eq!(s2, s1 + 16, "s1 and s2 must be adjacent in frame");
        let _pad = b.slot_bytes_untracked(8192, 16);
        let far_byte = b.slot_bytes(1, 1);
        let far_ovf = b.pair_slot(TY_I64);
        let far_val = b.slot(TY_I64);
        let ptr_slot = b.slot(TY_PTR);
        let far_base = b.slot_bytes_untracked(128, 16);
        b.push_frame_obj(far_base, 64);
        b.push_frame_obj(far_base + 64, 64);

        // Emit field-by-field writes into `fmt_args` (32 B) & `s1`, escaping `OP_FRAMEADDR` of `str_param` /
        // `fmt_args` / `s1`, far `OP_COPYN`, far `OP_ADDOVF`, and far `OP_JMPNZ`.
        let tgt = b.new_block();
        b.frame_addr(ptr_slot, str_param);
        b.frame_addr(ptr_slot, fmt_args);
        b.copy(TY_I64, fmt_args, far_val);
        b.copy(TY_I64, fmt_args + 8, far_val);
        b.copy(TY_I64, fmt_args + 16, far_val);
        b.copy(TY_I64, fmt_args + 24, far_val);
        b.frame_addr(ptr_slot, s1);
        b.copy(TY_I64, s1, far_val);
        b.copy(TY_I64, s1 + 8, far_val);
        b.op(OP_COPYN, TY_I8, 0, far_base, s2, 16);
        b.op(OP_ADDOVF_U, TY_I64, 0, far_ovf, far_val, far_val);
        b.jmp_nz(far_ovf + 8, tgt);
        b.jmp_nz(far_byte, tgt);
        b.place(tgt);
        b.ret();

        assert!(b.needs_far(), "far OP_JMPNZ / OP_ADDOVF / OP_COPYN must trigger far::legalize");
        let fn_start = b.first_op();
        let end = b.m.n_ops;
        let objs = build_did_far_frame_objs(
            b.recorded_frame_objs(),
            &b.m.ops.as_slice()[fn_start + 1..end],
        );
        b.finish();

        // `FuncBuilder::finish` skips `set_func_frame_objs` when `did_far == true`; verify our commit populates it.
        assert!(m.func_frame_objs.get(fid.0 as usize).is_none_or(|x| x.1 == 0));
        commit_did_far_frame_objs(&mut m, fid.0, fn_start, &objs);

        let (st, ln, rec_frame) = m.func_frame_objs[fid.0 as usize];
        assert!(ln > 0);
        let pro = m.ops.as_slice()[fn_start];
        let pro_frame = if (pro.flags & 7) == 1 {
            (pro.a as u64) | ((pro.b as u64) << 32)
        } else {
            pro.a as u64
        };
        assert_eq!(rec_frame as u64, pro_frame, "rec_frame must match final OP_PROLOGUE exactly");
        let stored = &m.frame_objs[st as usize..(st + ln) as usize];
        assert!(
            stored.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0),
            "stored did_far frame_objs must be strictly pairwise disjoint: {stored:?}"
        );
        // `TY_I128` param (`&str`) & 32 B `slot_bytes` written field-by-field MUST stay single intact objects!
        assert!(
            stored.contains(&(str_param, 16)),
            "TY_I128 param split into two TY_I64 OP_PARAMs must stay one 16 B object: {stored:?}"
        );
        assert!(
            stored.contains(&(fmt_args, 32)),
            "32 B slot_bytes written field-by-field must stay one 32 B object: {stored:?}"
        );
        // Adjacent structs stay separate (`s1` absorbed its 8 B sub-field copies without merging into `s2`).
        assert!(stored.contains(&(s1, 16)), "s1 must remain an isolated 16 B object: {stored:?}");
        assert!(stored.contains(&(s2, 16)), "s2 must remain separate from adjacent s1: {stored:?}");
        // Far overflow pair absorbs its value (`far_ovf..+8`) + flag (`far_ovf+8..+9`) into one 9 B range.
        assert!(stored.contains(&(far_ovf, 9)), "far OP_ADDOVF pair must merge into 9 B range: {stored:?}");
        // Adjacent `Base::Far` objects stay separate (and `OP_COPYN` of 16 B into `far_base` stayed inside `(far_base, 64)`).
        assert!(stored.contains(&(far_base, 64)), "far_objs[0] must stay 64 B: {stored:?}");
        assert!(stored.contains(&(far_base + 64, 64)), "far_objs[1] must stay 64 B: {stored:?}");
        // Every post-legalize `OP_FRAMEADDR` target must lie inside one recorded object.
        let post_ops: &[Op] = &m.ops.as_slice()[fn_start + 1..m.n_ops];
        for op in post_ops.iter().filter(|o| o.code == OP_FRAMEADDR) {
            assert!(
                stored.iter().any(|&(o, sz)| op.a >= o && op.a < o + sz),
                "post-legalize OP_FRAMEADDR({}) uncovered by {stored:?}",
                op.a
            );
        }
    }

    #[test]
    fn wave131_dynamic_out_args_208b_rav1e_and_compact_safety() {
        use concorde_codegen::ir::Caps;
        use concorde_gpu::MetalContext;

        assert_eq!(parse_needed_out_args("call needs 208 B of outgoing stack arguments, 192 reserved"), Some(208));
        assert_eq!(parse_needed_out_args("variadic call needs more than the 192 B reserved"), Some(384));
        assert_eq!(parse_needed_out_args("frame slot out of direct reach"), None);

        // Build a 34-argument (`208 B` outgoing stack args, matching `rav1e::daala_fdct64`) caller -> callee pair
        // with a >2 KiB frame so `peephole::compact` runs, verifying `[0..208)` is never clobbered and ARM64 JIT
        // returns the exact sum `1 + 2 + ... + 34 = 595`!
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 1024, funcs: 4, blocks: 16 }).unwrap();
        let f_callee = m.declare_func();
        let f_main = m.declare_func();
        m.entry_func = f_main.0;
        let arg_tys = [TY_I64; 34];

        {
            let mut b = FuncBuilder::new(&mut m, f_callee, OUT_ARGS);
            let ps = b.params(&arg_tys);
            let mut acc = b.konst_new(TY_I64, 0);
            for p in ps {
                acc = b.bin_new(OP_ADD, TY_I64, acc, p);
            }
            b.ret_val(TY_I64, acc);
            b.finish();
        }
        {
            let needed = 208u32.next_multiple_of(64);
            let mut b = FuncBuilder::new(&mut m, f_main, needed);
            // Pad frame past the compaction threshold so `compact_clean_scalar_slots` runs on `[needed..]`!
            let _dead_pad = b.slot_bytes_untracked(4096, 16);
            let mut call_args = Vec::with_capacity(34);
            for i in 1..=34u64 {
                let s = b.konst_new(TY_I64, i);
                call_args.push((TY_I64, s));
            }
            let r = b.call(f_callee, &call_args, Some(TY_I64)).unwrap();
            b.ret_val(TY_I64, r);
            b.finish();
            // Mark `OP_PROLOGUE.d = 2` so deferred peephole + frame compaction runs.
            let st = m.func_first_op.as_slice()[f_main.0 as usize] as usize;
            m.ops.as_mut_slice()[st].d = 2;
        }

        let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
        crate::peephole::optimize_and_prune_reachable(
            &mut m,
            &mut plan,
            true,
            true,
            true,
            false,
            crate::opt::OptCfg::NONE,
        );
        // Verify compaction kept `f_main`'s frame >= 208 B and never placed any scalar slot below 208 B!
        let st = m.func_first_op.as_slice()[f_main.0 as usize] as usize;
        assert!(m.ops.as_slice()[st].a >= 208, "frame {} < 208 B outgoing args", m.ops.as_slice()[st].a);

        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::jit::{JitConfig, JitImage};
            let mut jit = JitImage::load(&m, JitConfig::default()).unwrap();
            assert_eq!(jit.run(&["w131_208b"]).unwrap(), (34 * 35 / 2) as i32);
        }
    }
}
