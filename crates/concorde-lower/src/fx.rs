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
    /// A frame object at this offset from `sp`.
    Fr(u32),
    /// A pointer held in this slot.
    Ptr(Slot),
    /// An aggregate frame object at this offset into the function's far area, which `finish` puts above every slot
    /// (so narrow slots stay within the direct reach of their accesses, `IR.md` "Frame"); reached by `FrameAddr`.
    Far(u32),
    /// An object of a coroutine body (`CoroFx::objs`): its upvars, its tag and every object it makes. Where it lives
    /// (the coroutine, or the frame) is decided when the body is finished (`coro_live.rs`); every access computes its
    /// address with an op `finish` patches.
    Obj(u32),
    /// An object of 16 MiB or more at this offset into the huge area, which `finish` puts above the far area (the
    /// frame may pass 4 GiB: `huge-stacks`' `[u8; u32::MAX as usize]`); reached by `FrameAddr`.
    Huge(u32),
}

/// A place: a base plus a byte offset, with the metadata slot (length or vtable) of an unsized place.
#[derive(Clone, Copy, Debug)]
pub struct Pl {
    pub b: Base,
    pub off: u32,
    pub meta: Option<Slot>,
}

/// One active inlined callee frame (`inline.rs`): redirects early `return` inside an inlined callee to store its value
/// into `ret_dst`, drop only the callee's own scopes/temporaries/partial args, and branch to `exit_blk`.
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
    pub const EMPTY: InlineFrame = InlineFrame {
        def: 0,
        ret_ty: 0,
        ret_dst: None,
        exit_blk: Block(0),
        scope_depth: 0,
        marks: (0, 0),
    };
}

#[derive(Clone, Copy)]
pub struct DropEnt {
    pub pl: Pl,
    pub ty: u32,
    pub flag: Slot,
    /// Creation order (`Fx::new_ent`).
    pub seq: u32,
    /// For a temporary, the scope depth it is dropped at (its statement's scope; a block tail's under edition 2021 and
    /// older: the enclosing one). Live entries are dropped deepest first, newest first within a depth (`live_ents`).
    pub depth: u32,
}

/// The label of a `try` block on `Fx::loops` (a `?` inside breaks to it; no break or continue names it).
pub const TRY_LABEL: u32 = u32::MAX - 1;

pub struct LoopCx {
    pub label: u32,
    pub brk: Block,
    pub cont: Option<Block>,
    pub res: Option<Pl>,
    pub depth: usize,
    pub node: u32,
    /// `temps.len()` and `arg_ents.len()` when the loop began: a `break` or `continue` drops the temporaries and
    /// evaluated operands made since, with the scopes from `depth` (`drop_exit`).
    pub marks: (usize, usize),
}

/// The environment of a closure body being lowered.
pub struct CloEnv {
    pub info: ClosT,
    pub env_ptr: Slot,
    /// Field offsets of the captures in the closure object.
    pub offs: Vec<u32>,
}

/// An object of a coroutine body (`Base::Obj`): its size, alignment and largest niche (a local's, at its offset 0).
#[derive(Clone, Copy)]
pub struct CoroObj {
    pub size: u32,
    pub align: u32,
    pub niche: Option<concorde_layout::abi::Niche>,
    /// The statement being lowered when it was made (`CoroFx::stmt_objs` depth; `u32::MAX`: none), and whether its
    /// storage already ends somewhere (a local's scope, a statement, an extended temporary's scope).
    pub stmt: u32,
    pub scoped: bool,
}

/// The body of a coroutine being lowered (`coro.rs`): what it saves while suspended is what is live across each
/// suspension point, laid out as rustc lays out coroutines (`coro_live.rs`).
pub struct CoroFx {
    pub flavor: u32,
    /// The coroutine (the first parameter).
    pub env: Slot,
    /// Whether one object wanted more than 16-byte alignment (an error at the end).
    pub too_aligned: bool,
    /// Borrows may live across a suspension (`static` coroutines, `async` bodies): a borrowed object is live until
    /// its storage ends (rustc's `movable`).
    pub immovable: bool,
    /// The objects: the upvars (`0..n_up`), the tag (`n_up`), then what the body makes (`Fx::obj`).
    pub objs: Vec<CoroObj>,
    pub n_up: u32,
    /// Ops that compute an object's address (`AddI` from the coroutine; `finish` makes it `FrameAddr` for an object
    /// in the frame): (op index, object, offset into it).
    pub addr_ops: Vec<(usize, u32, u32)>,
    /// What the body does to its objects, by op (`coro_live::EV_*`): (op index, kind, object), in emission order.
    pub events: Vec<(u32, u8, u32)>,
    /// Stores of the tag (an `I32` value; `finish` gives the store the tag's type).
    pub tag_ops: Vec<usize>,
    /// Per suspension point: the block that saves what is live there (emitted by `finish`) and the one that returns
    /// after it, the blocks that restore it before going on (resume) or dropping (drop mode), and the drop path's first
    /// block.
    pub saves: Vec<(Block, Block)>,
    pub restores: Vec<(Block, Block)>,
    pub drop_paths: Vec<Block>,
    /// A slot that holds 0 on every entry (`finish` makes branches on drop flags whose value is known use it).
    pub zero: Slot,
    /// Objects whose storage ends when the scope at that depth ends (locals, awaited futures).
    pub scoped: Vec<(u32, usize)>,
    /// The drop flags (a saved one is a `bool`, as rustc's), when the body is finished.
    pub flag_slots: Vec<Slot>,
    /// The first captures that are the parameters of an `async fn` (or `async` closure) and the locals they move into
    /// (`own_captures_in`); a use of such a capture names its local.
    pub param_caps: usize,
    pub cap_local: FxMap<usize, Pl>,
    /// Per statement being lowered (innermost last), the borrowed temporaries made in it: their storage ends with it
    /// (rustc's temporary scope), unless a `let` initializer extends them.
    pub stmt_objs: Vec<Vec<u32>>,
    /// The objects each `EV_DEADALL` keeps (`coro_dead_all_but`).
    pub keeps: Vec<Vec<u32>>,
    /// A `super let` is being lowered: its bindings' storage does not end with their block.
    pub super_let: bool,
    /// Drops emitted now are synchronous even in an `async` body (landing pads, drop paths: `async_drop.rs`).
    pub sync_drops: bool,
    /// The resume argument (over its parameter) and its type.
    pub arg: Pl,
    pub arg_ty: u32,
    /// 0 resume, 1 drop.
    pub mode: Slot,
    /// Per suspend point k (state `3 + k`): the block that goes on after it, and the entries live there (its drop
    /// path).
    pub resumes: Vec<Block>,
    pub suspend_live: Vec<Vec<DropEnt>>,
    /// Slots every suspension and resumption reuses: an address and a state constant (a coroutine with many suspend
    /// points would otherwise push narrow slots out of reach).
    pub scratch: [Slot; 2],
    /// The resume fn's result (`CoroutineState<Y, R>`, `Poll<R>`, `Option<Y>`), the yield and the return types.
    pub state_ty: u32,
    pub yield_ty: u32,
    pub value_ty: u32,
    /// The entry's dispatch (emitted by `finish`), where the body starts (state 0), and the entries of the by-value
    /// captures (the drop path of state 0).
    pub dispatch: Block,
    pub start: Block,
    pub start_ents: Vec<DropEnt>,
    /// The coroutine node (the location of its resumed-after panics).
    pub node: u32,
    /// The type being lowered (what it saves is measured, or checked against the measurement).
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

impl FxScratch {
    const MAX_FREE_SCOPES: usize = 16;

    /// Clears every pooled collection while retaining warm heap capacity (and ensures `scopes` has 1 empty root vec).
    pub fn clear_for_reuse(&mut self) {
        self.locals.clear();
        self.lflag.clear();
        self.temps.clear();
        self.or_sel.clear();
        self.or_force.clear();
        self.guard_ptrs.clear();
        self.guard_aliased.clear();
        self.guard_refs.clear();
        self.cap_ents.clear();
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
        self.loops.clear();
        self.flags.clear();
        self.panics.clear();
        self.far_ops.clear();
        self.huge_ops.clear();
        self.tmemo.clear();
        self.temp_moved.clear();
        self.box_temps.clear();
        self.fields_only.clear();
        self.open_temps.clear();
        self.dropping.clear();
        self.part_flags.clear();
        self.pads.clear();
        self.pending_pads.clear();
        self.arg_ents.clear();
        self.or_alias.clear();
        self.level_stack.clear();
        self.built_args.clear();
    }
}

pub struct Fx<'c, 'a, 'm> {
    pub cx: &'c mut Cx<'a>,
    pub b: FuncBuilder<'m>,
    pub tb: std::sync::Arc<TypedBody>,
    pub args: Vec<u32>,
    pub locals: FxMap<u32, (Pl, u32)>,
    /// Binding node -> its drop flag.
    pub lflag: FxMap<u32, Slot>,
    /// Temporaries of the current statement that need drops.
    pub temps: Vec<DropEnt>,
    /// Temporaries are extended to the enclosing scope (a `let` initializer's `&rvalue`): to scope `extend_to`.
    pub extending: bool,
    /// The place being computed is (part of) the operand of a `&` (`ref_expr`): its base's temporary is extended with
    /// the borrow. A value expression clears it (`expr_raw`): a field read by value in an extending context
    /// (`let v = (temp().1, 2);`) drops the temporary with the statement.
    pub place_ext: bool,
    pub extend_to: usize,
    /// While a simple `let`'s initializer runs: (its scope, the index of its binding's entry there), where extended
    /// temporaries go (before the binding: rustc drops them after it).
    pub ext_at: Option<(usize, usize)>,
    /// The flag of the last temporary `reg_temp` registered.
    pub reg_temp_flag: Slot,
    /// Per or-pattern node, the slot `test_pat` puts the index of the matching alternative in (`bind_pat` reads it).
    pub or_sel: FxMap<u32, Slot>,
    /// Per or-pattern node of a guarded arm being retried (`match_expr`): the slot holding the one alternative
    /// `test_pat` tests.
    pub or_force: FxMap<u32, Slot>,
    /// A match guard is being bound (`match_expr`): by-value bindings name the matched place (`guard_ptrs`, by binding
    /// root), listed in `guard_aliased` until the arm binds them for real.
    pub guard_bind: bool,
    pub guard_ptrs: FxMap<u32, Slot>,
    pub guard_aliased: Vec<u32>,
    /// The by-reference bindings (roots) the guard bound: the arm keeps their locals (rustc binds them once, before
    /// the guard: `&z` of a `ref mut z` is one address in both).
    pub guard_refs: Vec<u32>,
    /// In a `FnOnce` closure body, its by-value captures of parts of variables: (variable, path, drop flag).
    pub cap_ents: Vec<(u32, Vec<u32>, Slot)>,
    /// The statements of a block being lowered are in a block a `let` initializer extends (`super let`).
    pub super_ext: bool,
    /// The statement being lowered is a `super let` in a block no `let` extends: `stmt` leaves the temporaries it made
    /// (and its binding) to the statement around the block (`let_stmt_in`).
    pub hold_temps: bool,
    pub scopes: Vec<Vec<DropEnt>>,
    pub free_scopes: Vec<Vec<DropEnt>>,
    pub loops: Vec<LoopCx>,
    pub ret_ty: u32,
    pub sret: Option<Slot>,
    pub flags: Vec<Slot>,
    pub init_blk: Block,
    pub body_blk: Block,
    /// Check sites whose panic blocks are emitted at the end (`panic.rs`).
    pub panics: Vec<crate::panic::PanicSite>,
    /// The hidden `&'static Location` parameter of a `#[track_caller]` instance.
    pub caller_loc: Option<Slot>,
    /// The body node whose code is being emitted (the site of calls and checks).
    pub site: u32,
    /// A token that overrides `site` for the next location (an overloaded index call: rustc uses its brackets).
    pub site_tok: Option<u32>,
    /// The far area: its size and alignment, and the `FrameAddr` ops that address it (patched by `finish`).
    pub far_size: u32,
    pub far_align: u32,
    pub far_ops: Vec<usize>,
    /// The huge area (`Base::Huge`): its size and alignment, and the `FrameAddr` ops that address it.
    pub huge_size: u64,
    pub huge_align: u32,
    pub huge_ops: Vec<usize>,
    pub tmemo: FxMap<u32, u32>,
    pub clo: Option<CloEnv>,
    /// A const or static initializer: `&rvalue` points into the data image, not the frame (rustc evaluates the
    /// initializer at compile time, so the referent outlives it; the frame of a run initializer does not).
    pub promote: bool,
    /// Parts moved out of a temporary (by its drop flag): byte ranges (offset into the temporary, size). Its drop
    /// then drops the other fields only.
    pub temp_moved: FxMap<Slot, Vec<(u32, u32)>>,
    /// Boxes made temporaries by a deref adjustment (`Box::new(b).into_iter()` through the box): the base of their
    /// contents' place, the box's place and the contents' size. A move of all of the contents frees the box without
    /// dropping them (`note_temp_move`).
    pub box_temps: Vec<(Base, Pl, u32)>,
    /// Drop entries (by flag) that drop a value's fields without its `Drop::drop`: an enum's, guarding the call of
    /// its `Drop::drop` in its drop glue (`drop_fields`).
    pub fields_only: Vec<Slot>,
    /// Temporaries (by flag) a pattern binding may move a part of (`note_pat_move`): their drop is rustc's open drop
    /// whether or not the part moved at run time (an array's elements as a ladder, `drop_parts`), as rustc decides it
    /// from the moves that reach the drop, and the end of the statement is reached from every arm.
    pub open_temps: Vec<Slot>,
    /// While `drop_ent` drops one of `open_temps`.
    pub open_drop: bool,
    /// The entries being dropped (`drop_ent`, by `seq`): a call of their drop unwinds to the entries after them, as
    /// rustc's drop of a place unwinds to the rest of its scope (their flags are cleared anyway).
    pub dropping: Vec<u32>,
    /// Per local, the paths the body may move out of (`moves.rs`, computed at the first declaration).
    pub move_cands: Option<FxMap<u32, Vec<Vec<u32>>>>,
    /// The part flags of a local, by its drop flag: (path, flag set when that part is moved out).
    pub part_flags: FxMap<Slot, Vec<(Vec<u32>, Slot)>>,
    /// Unwinding (`unwind.rs`): the module has a personality, so calls get landing pads.
    pub unwinds: bool,
    /// The last `DropEnt::seq` handed out.
    pub ent_seq: u32,
    /// Landing pads by the live entries they drop (their `seq`s, newest first), and those not emitted yet.
    pub pads: FxMap<Vec<u32>, Block>,
    pub pending_pads: Vec<(Block, Vec<DropEnt>)>,
    /// The landing pad every call gets meanwhile (`Op::b` form), instead of the live entries': the terminate pad in
    /// cleanup code, a check site's pad in its panic block.
    pub unwind_override: Option<u32>,
    /// Call arguments evaluated while the later ones are (`eval_args`): drop entries for the landing pads only.
    pub arg_ents: Vec<DropEnt>,
    /// The call node of a `become` being lowered (`become_expr`), and the call node `call` is lowering: `emit_call` of
    /// that call makes it a tail call.
    pub become_call: Option<u32>,
    pub cur_call: Option<u32>,
    /// `&CONST[i]`: the next `index_place` promotes its array base (`ref_expr`).
    pub promote_base: bool,
    /// While an or-pattern binds (`bind_or`): the binding roots declared in it, which every alternative shares.
    pub or_roots: Option<Vec<u32>>,
    /// Bindings of an or-pattern's later alternatives the body's alias table does not link to the first's (pattern
    /// parameters): binding node -> the first alternative's (`binding_root`).
    pub or_alias: FxMap<u32, u32>,
    /// The edition of the crate whose body is lowered: a block's tail temporaries are dropped before its locals in
    /// 2024, after them before (`block_expr`).
    pub edition: u16,
    /// While a block's tail is evaluated under edition 2021 and older, the depth its temporaries get (the enclosing
    /// scope's); `push_scope` saves and clears it, `pop_scope` restores it.
    pub tail_level: Option<u32>,
    /// The next block is a terminating scope (a branch, a loop body, a match arm: `term_into`): before 2024 its tail's
    /// temporaries are dropped at its end; elsewhere they are left to the enclosing statement.
    pub term_block: bool,
    pub level_stack: Vec<Option<u32>>,
    /// The next call's callee cannot unwind (`Cx::cannot_unwind`): it gets no landing pad (`with_pad` clears it).
    pub callee_nounwind: bool,
    /// The fn's ABI cannot unwind (`Cx::nounwind_abi`): its landing pads end in `panic_cannot_unwind` instead of
    /// `_Unwind_Resume`, and a call without one gets that abort as its pad.
    pub nounwind: bool,
    /// The blocks that abort a panic out of cleanup code (`panic_in_cleanup`) and out of a fn whose ABI cannot unwind
    /// (`panic_cannot_unwind`), once needed.
    pub terminate: [Option<Block>; 2],
    /// A coroutine body (`coro.rs`).
    pub coro: Option<Box<CoroFx>>,
    /// Where the value of the node being lowered next is built (`expr_dest`): (node, place, size). An aggregate, a
    /// block, `if`, `match` or loop, or a call's result is made there instead of in an object of its own that is then
    /// copied (`take_dest`).
    pub dest: Option<(u32, Pl, u32)>,
    /// Scalar destination slot (`expr_dest` for alias-free `Base::Fr` scalars): `(node, slot, ir_ty)`.
    pub sc_dest: Option<(u32, Slot, u8)>,
    /// The result place of the call being emitted (`call_node`: its arguments are evaluated): (result type, place).
    /// The call's callee writes its result there (`emit_call`).
    pub sret_dst: Option<(u32, Pl)>,
    /// The 8-byte scalar result slot of the call being emitted (`final_call` -> `emit_call` / `try_inline_leaf`).
    pub sc_call_dst: Option<(u32, Slot)>,
    /// Call arguments built in the copy the callee owns (`eval_args`): `emit_call` passes them without another copy.
    pub built_args: Vec<Pl>,
    /// Active inlined callee frames (`inline.rs`: fixed stack guarding against cycles, capping depth `<= 4`, and
    /// redirecting early `return` to the callee's exit block).
    pub inline_frames: [InlineFrame; 4],
    pub inline_depth: u8,
    /// Whether the outermost function being lowered belongs to the user crate or a workspace library crate.
    pub inline_root_user: bool,
    /// High-water mark of `Base::Fr` frame slot offsets allocated via `Fx::obj` / `Fx::tmp` (`place.rs` keeps
    /// `17..=32 B` SROA objects in `Base::Fr` while `fr_top < 2048` to preserve narrow-slot `< 4096` reach).
    pub(crate) fr_top: u32,
}

pub const OUT_ARGS: u32 = 192;

impl<'c, 'a, 'm> Fx<'c, 'a, 'm> {
    pub fn new(
        cx: &'c mut Cx<'a>,
        m: &'m mut ModuleBuf,
        fid: FuncId,
        tb: std::sync::Arc<TypedBody>,
        args: Vec<u32>,
    ) -> Self {
        let mut b = FuncBuilder::new(m, fid, OUT_ARGS);
        let fr_top = OUT_ARGS + cx.small_reserve;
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
            terminate: [None; 2],
            coro,
            dest: None,
            sc_dest: None,
            sret_dst: None,
            sc_call_dst: None,
            built_args: sc.built_args,
            inline_frames: [InlineFrame::EMPTY; 4],
            inline_depth: 0,
            inline_root_user,
            fr_top,
        }
    }

    /// Lowers instance `key` into function `fid` (`with_far_retry`). A function (no coroutine body) whose frame objects
    /// pass `colour::COLOUR_MIN` is lowered again for colouring (`colour.rs`), and a third time as before if that fails.
    pub fn lower_key(cx: &mut Cx<'a>, m: &mut ModuleBuf, key: &Key, fid: FuncId) -> R<()> {
        let saved = (m.n_ops, m.n_blocks, m.bound_words);
        let far0 = std::mem::take(&mut cx.far_peak);
        let r = Self::with_far_retry(cx, m, |cx, m| Self::lower_key_once(cx, m, key, fid));
        let far = std::mem::replace(&mut cx.far_peak, far0);
        let colour = r.is_ok()
            && !cx.ceval.mode
            && !matches!(key.kind, kind::CORO | kind::CORO_SHIM | kind::CORO_MOVE | kind::CORO_MOVE_SHIM)
            && far >= crate::colour::COLOUR_MIN;
        if !colour {
            return r;
        }
        // (The references the plain lowering logged stay: the same, in the same order, `refs.rs`.)
        m.block_first_op.as_mut_slice()[saved.1..m.n_blocks].fill(0);
        (m.n_ops, m.n_blocks, m.bound_words) = saved;
        cx.colour_retry = true;
        let rc = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Self::with_far_retry(cx, m, |cx, m| Self::lower_key_once(cx, m, key, fid))
        }));
        cx.colour_retry = false;
        match rc {
            Ok(Ok(())) => Ok(()),
            _ => {
                m.block_first_op.as_mut_slice()[saved.1..m.n_blocks].fill(0);
                (m.n_ops, m.n_blocks, m.bound_words) = saved;
                Self::with_far_retry(cx, m, |cx, m| Self::lower_key_once(cx, m, key, fid))
            }
        }
    }

    /// Runs `f`, which lowers one function into `m`. A function whose slots end up out of direct reach (more than
    /// 4 KiB of narrow slots before them, more than 32 KiB of words) is lowered again with a pool for narrow slots
    /// reserved first and the rest made reachable when it is finished (`FuncBuilder::allow_far`).
    pub fn with_far_retry(
        cx: &mut Cx<'a>,
        m: &mut ModuleBuf,
        mut f: impl FnMut(&mut Cx<'a>, &mut ModuleBuf) -> R<()>,
    ) -> R<()> {
        let saved = (m.n_ops, m.n_blocks, m.bound_words);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(cx, m)));
        match r {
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
                m.block_first_op.as_mut_slice()[saved.1..m.n_blocks].fill(0);
                (m.n_ops, m.n_blocks, m.bound_words) = saved;
                // The reserve is for this function only: it must not outlive the retry, even when the retry panics (a
                // reserve left behind put every later function of the shard's slots out of reach).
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
        // Per function; a const evaluated meanwhile lowers its own and puts this one's back.
        let ovf = std::mem::replace(&mut cx.ovf, true);
        cx.ovf = cx.overflow_checks(key);
        let ctx = cx.inherit_ctx(key);
        let inh = std::mem::replace(&mut cx.inh_ctx, ctx);
        let has_infer = cx.key_has_infer(key);
        let tag = if has_infer { cx.infer_tag(key) } else { (key.kind, key.def, 0) };
        let saved_tag = std::mem::replace(&mut cx.cur_key_tag, tag);
        let saved_infer = std::mem::replace(&mut cx.cur_has_infer, has_infer);
        let r = Self::lower_key_dispatch(cx, m, key.clone(), fid);
        cx.cur_key_tag = saved_tag;
        cx.cur_has_infer = saved_infer;
        cx.ovf = ovf;
        cx.inh_ctx = inh;
        r
    }

    fn lower_key_dispatch(cx: &mut Cx<'a>, m: &mut ModuleBuf, key: Key, fid: FuncId) -> R<()> {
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
        if self.far_size > 0 {
            let base = self.b.slot_bytes(self.far_size.max(32), self.far_align);
            for &i in &self.far_ops {
                self.b.m.ops.as_mut_slice()[i].a += base;
            }
        }
        if self.huge_size > 0 {
            let base = self.b.reserve_huge(self.huge_size, self.huge_align);
            for &i in &self.huge_ops {
                let op = &mut self.b.m.ops.as_mut_slice()[i];
                op.a = u32::try_from(base + op.a as u64).map_err(|_| "a frame address past 4 GiB")?;
            }
        }
        if self.colouring() {
            self.colour_finish()?;
        } else if self.coro.is_some() {
            self.coro_finish()?;
        } else if !self.cx.ceval.mode && self.cx.small_reserve == 0 && !self.b.needs_far() {
            let policy = self.cx.opt_policy();
            if policy.peephole {
                let fn_start = self.b.first_op();
                if policy.peephole_unlimited
                    || self.b.m.n_ops.saturating_sub(fn_start) <= crate::peephole::NORMAL_MAX_OPS
                {
                    // Defer peephole to parallel post-reachability (`worklist/names.rs` -> `optimize_and_prune_reachable`)
                    // after `self.b.finish()` so dead unreached functions pay 0 ms and `x19..x22` pinning sees final frames.
                    self.b.m.ops.as_mut_slice()[fn_start].d = 1;
                }
            }
        }
        self.return_scratch();
        self.b.finish();
        Ok(())
    }

    /// Returns this function's reusable collections back to `self.cx.fx_scratch` for subsequent functions on this shard.
    pub fn return_scratch(&mut self) {
        let mut sc = FxScratch {
            locals: std::mem::take(&mut self.locals),
            lflag: std::mem::take(&mut self.lflag),
            temps: std::mem::take(&mut self.temps),
            or_sel: std::mem::take(&mut self.or_sel),
            or_force: std::mem::take(&mut self.or_force),
            guard_ptrs: std::mem::take(&mut self.guard_ptrs),
            guard_aliased: std::mem::take(&mut self.guard_aliased),
            guard_refs: std::mem::take(&mut self.guard_refs),
            cap_ents: std::mem::take(&mut self.cap_ents),
            scopes: std::mem::take(&mut self.scopes),
            free_scopes: std::mem::take(&mut self.free_scopes),
            loops: std::mem::take(&mut self.loops),
            flags: std::mem::take(&mut self.flags),
            panics: std::mem::take(&mut self.panics),
            far_ops: std::mem::take(&mut self.far_ops),
            huge_ops: std::mem::take(&mut self.huge_ops),
            tmemo: std::mem::take(&mut self.tmemo),
            temp_moved: std::mem::take(&mut self.temp_moved),
            box_temps: std::mem::take(&mut self.box_temps),
            fields_only: std::mem::take(&mut self.fields_only),
            open_temps: std::mem::take(&mut self.open_temps),
            dropping: std::mem::take(&mut self.dropping),
            part_flags: std::mem::take(&mut self.part_flags),
            pads: std::mem::take(&mut self.pads),
            pending_pads: std::mem::take(&mut self.pending_pads),
            arg_ents: std::mem::take(&mut self.arg_ents),
            or_alias: std::mem::take(&mut self.or_alias),
            level_stack: std::mem::take(&mut self.level_stack),
            built_args: std::mem::take(&mut self.built_args),
        };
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

    /// Pops the innermost scope without dropping anything, recycling its `Vec` into `free_scopes`.
    pub fn pop_scope_quiet(&mut self) {
        self.tail_level = self.level_stack.pop().flatten();
        if let Some(mut ents) = self.scopes.pop() {
            if self.coro.is_some() {
                self.coro_scope_end(self.scopes.len(), &ents);
            }
            if self.free_scopes.len() < FxScratch::MAX_FREE_SCOPES {
                ents.clear();
                self.free_scopes.push(ents);
            }
        }
    }

    /// Pops a synthetic drop-ladder scope (`drop_fields`, `drop_elems`) without ending the dropped place's storage.
    pub fn pop_drop_scope(&mut self) {
        self.tail_level = self.level_stack.pop().flatten();
        if let Some(mut ents) = self.scopes.pop()
            && self.free_scopes.len() < FxScratch::MAX_FREE_SCOPES
        {
            ents.clear();
            self.free_scopes.push(ents);
        }
        if self.coro.is_some() {
            self.coro_scope_end(self.scopes.len(), &[]);
        }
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
        assert!(sc.far_ops.is_empty() && sc.huge_ops.is_empty() && sc.tmemo.is_empty());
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
