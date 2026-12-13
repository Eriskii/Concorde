//! Instruction set of the parser machine, shared by the grammar assembler (`program`), the shader (`parse.metal`)
//! and the CPU interpreter (`cpu::exec`).
//!
//! An instruction is two `u32` words:
//! `w0 = op | a << 8 | b << 20` (`a`, `b`: 12 bits each), `w1 = t | c << 20` (`t`: 20 bits, `c`: 12 bits).
//! Sets are 128-bit class bitmaps stored 4 words each; set 0 means "no check", set 1 is the set of all classes.
//!
//! Opcodes and lookahead ids are defined once, by `isa_enum!` below. The enums it generates are what the assembler
//! emits, what the CPU interpreter matches on (exhaustively: a new opcode does not compile until `cpu/exec.rs` handles
//! it) and, through `msl_defs`, what the shader's `#define`s are made of, so the three cannot drift apart. The shader's
//! `switch` itself is checked against the same list by `tests/isa_sync.rs`.

/// Defines a `#[repr(u8)]` enum of machine codes: variant, value and the name the shader knows it by
/// (`#define <prefix><name> <value>u`), plus `ALL`, `from_raw`, `msl_name`, `msl_defs` and a compile-time check that
/// the values are distinct.
macro_rules! isa_enum {
    (
        $(#[$meta:meta])*
        $name:ident, $prefix:literal {
            $($(#[$vmeta:meta])* $variant:ident = $val:literal $msl:literal,)*
        }
    ) => {
        $(#[$meta])*
        #[repr(u8)]
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        pub enum $name {
            $($(#[$vmeta])* $variant = $val,)*
        }

        impl $name {
            /// Every variant, in declaration order.
            pub const ALL: &'static [$name] = &[$($name::$variant),*];

            /// The variant with raw value `v`, if any.
            pub const fn from_raw(v: u8) -> Option<$name> {
                match v {
                    $($val => Some($name::$variant),)*
                    _ => None,
                }
            }

            /// Name of the shader constant without its prefix (`"JMP"` for `OP_JMP`).
            pub const fn msl_name(self) -> &'static str {
                match self {
                    $($name::$variant => $msl,)*
                }
            }

            /// `#define <prefix><name> <value>u` for every variant.
            pub fn msl_defs() -> String {
                let mut s = String::new();
                for v in Self::ALL {
                    s.push_str(&format!("#define {}{} {}u\n", $prefix, v.msl_name(), *v as u8));
                }
                s
            }
        }

        const _: () = {
            let all = $name::ALL;
            let mut i = 0;
            while i < all.len() {
                let mut j = i + 1;
                while j < all.len() {
                    assert!(all[i] as u8 != all[j] as u8, concat!("two ", stringify!($name), " variants share a value"));
                    j += 1;
                }
                i += 1;
            }
        };
    };
}

isa_enum! {
    /// Opcodes of the parser machine (`OP_*` in the shader).
    Op, "OP_" {
        Jmp = 1 "JMP",
        Call = 2 "CALL",
        Ret = 3 "RET",
        /// `IF a [b [c]] -> t`: jump if class(pos) in set a, and (if b) class(next) in set b, and (if c) the one after in c.
        If = 4 "IF",
        /// Same with the condition inverted.
        IfN = 5 "IFN",
        /// Require class(pos) in set a and advance one terminal; otherwise a parse error at pos.
        Exp = 6 "EXP",
        Adv = 7 "ADV",
        /// Open node of kind `a` at pos (push a frame).
        Open = 8 "OPEN",
        Close = 9 "CLOSE",
        /// Leaf node of kind `a` over one terminal, payload = aux of the terminal's first token.
        Leaf = 10 "LEAF",
        /// Replace the kind of the innermost open node (the record `par`: for a unit that starts inside a node, such
        /// as a chunk of a struct literal's fields, that is the unit's owner).
        SetK = 11 "SETK",
        /// OR `t` into the flags (upper 16 bits of the head word) of the innermost open node.
        Flag = 12 "FLAG",
        PayTok = 13 "PAYTOK",
        PayImm = 14 "PAYIMM",
        /// Payload = token index of the current terminal minus `a` (phase 2 uses `a = 1` to name the token just
        /// consumed).
        PayPos = 15 "PAYPOS",
        /// Increment / publish a counter kept in the innermost node frame.
        CntInc = 16 "CNTINC",
        PayCnt = 17 "PAYCNT",
        /// Skip a whole delimited group starting at pos.
        SkipG = 18 "SKIPG",
        /// Skip an opaque expression: stops before a depth-0 token in set `a`, a closing delimiter or the end.
        /// `b & 1`: track turbofish angle brackets so commas inside `::<A, B>` do not terminate.
        SkipX = 19 "SKIPX",
        /// Enter the delimited group at pos: the group's close becomes the end of input until `EXIT`.
        Enter = 20 "ENTER",
        Exit = 21 "EXIT",
        ToEnd = 22 "TOEND",
        /// At `{`: if the group has at least `split_min` tokens, queue its contents as a new unit, skip it and jump to
        /// `t`.
        Spawn = 23 "SPAWN",
        Err = 24 "ERR",
        /// Lookahead predicates: sub-operation (`Look`) in `a`, set in `b`, target `t`, bit 0 of `c` inverts.
        IfX = 25 "IFX",
        /// Jump to `jt[a * 128 + class(pos)]`. A table entry of `JT_RET` means: return (as `OP_RET`), so a rule can
        /// end in a switch whose default is "done". Also applies to `OP_SWITCHX`.
        Switch = 26 "SWITCH",
        /// Fused attribute: `#[..]` or `#![..]` at pos becomes one leaf node of kind `a`; payload = symbol of the
        /// first token inside the brackets; bit 0 of the flags marks an inner attribute.
        Attr = 27 "ATTR",
        /// At the start of an item list: if it has at least `split_big` tokens, cut it at item boundaries (a depth-0
        /// `;` or `{..}` group followed by an item-start token) into chunks of about `chunk` tokens, queue each chunk
        /// as a unit, consume the whole list and jump to `t`. Falls through when the list is small or has no
        /// boundary.
        SplitIf = 28 "SPLITIF",
        /// Phase 2. Open a node of kind `a` whose first child is the most recently completed node (`lastrec`: the
        /// last node closed or created by a leaf op in this unit); the new node starts at that node's first token and
        /// takes its place under the current parent. Pushes a frame like `OPEN`; `CLOSE` ends it. Fails with
        /// `ERR_WRAP` if nothing was completed yet.
        Wrap = 29 "WRAP",
        /// Like `OP_LEAF` but the payload is the token index of the terminal (literals, tuple field indices).
        LeafPos = 30 "LEAFPOS",
        /// Binary operator step of the expression loop. Decodes the operator at pos natively (see `binop_decode` in
        /// `parse_look.metal`: glues `&&`, `>>=`, `+=` ... from single-char terminals using the JOINT flag, plus
        /// `..`, `..=` and `as`). Fields: `t` = exit target, `a` = cast target, `b` = range target, `c` = rhs rule
        /// pc. If there is no operator, its left binding power is below `ctx & CTX_MINP_MASK`, or `pos == blkpos` (a
        /// block-like statement expression just ended), jump to `t`. Otherwise: `WRAP` a node (kind and flags from
        /// the operator table), consume the operator tokens, then for `as` jump to `a`, for `..`/`..=` jump to `b`
        /// (the node gets `F_RANGE_LO`), else `CALLX c` with the new context
        /// `(ctx & !(CTX_MINP_MASK | CTX_STMT)) | right_binding_power` and continue at pc+1.
        BinOp = 31 "BINOP",
        /// `CALL t` with a modified context: push `(pc+1) | ctx << 12`, then `ctx = (ctx & !b) | (a & b)`. `RET`
        /// restores.
        CallX = 32 "CALLX",
        /// `ctx = (ctx & !b) | (a & b)` in place (restored by the enclosing rule's `RET`).
        Ctx = 33 "CTX",
        /// `a == 0`: if `ctx & CTX_STMT`, `blkpos = pos` (a block-like expression in statement position ended here).
        /// `a == 1`: `blkpos = NONE` (a prefix operator wrapped the block-like expression, so the statement goes on).
        /// `a == 2` (a brace macro call): as `a == 0`, but not in a match arm (`ctx & CTX_ARM`).
        BlkMark = 34 "BLKMARK",
        /// Jump to `jt[a * 128 + v]` where `v` is a native classification of the position selected by sub-operation
        /// `b` (`Look::StmtKind`, `Look::PathKind`).
        SwitchX = 35 "SWITCHX",
        /// At the start of a group's contents (after `ENTER`): if the contents have at least `split_big` tokens, find
        /// boundaries natively and queue chunks as units of entry `ENTRY_STMTS`/`ENTRY_ELEMS`/`ENTRY_ARMS`/
        /// `ENTRY_FIELDS` (`a` = 0..3), consume the contents and jump to `t`. With `a = 4` it is positioned at the
        /// `else` after the first block of an `if` and cuts the rest of the chain (`else if cond { .. }` ... `else
        /// { .. }`) into branch chunks of entry `ENTRY_ELSE` (only when the chain has at least `split_big` tokens and
        /// no condition contains a block-like token): pos moves to the end of the chain and the op jumps to `t`. With
        /// no safe boundary it falls through, except that a statement list (`a = 0`) with at least `split_big`
        /// tokens, when `CTX_TOP` is clear, is queued whole as one `ENTRY_STMTS` unit (jump to `t`).
        SplitBody = 36 "SPLITBODY",
        /// Fused plain path. `t` = slow target, `a` = node kind (`E_PATH` or `TY_PATH`), `b` = mode (0 expression,
        /// 1 type). Matches `[::] seg (:: seg)*` where `seg` is a path segment terminal and no `::` is followed by `<`
        /// or by a non-segment; in mode 1 the terminal after the path must also not be `<`, `(` or `!`. On a match it
        /// creates a node of kind `a` (flag `GLOBAL` for a leading `::`, first token = pos, last token = end of the
        /// path) with one `PATH_SEG` leaf child per segment (payload = aux of the segment token), makes the node
        /// `lastrec`, advances pos past the path and continues at pc+1. Otherwise nothing is created and it jumps to
        /// `t`.
        Path = 37 "PATH",
        /// Advance over consecutive terminals whose class is in set `a` (none is fine): the doc comments in front
        /// of an item cost one instruction instead of three each.
        SkipSet = 38 "SKIPSET",
    }
}

isa_enum! {
    /// Native lookahead predicates of `OP_IFX` and classifiers of `OP_SWITCHX` (`X_*` in the shader).
    Look, "X_" {
        AfterPath = 1 "AFTER_PATH",
        Range = 2 "RANGE",
        /// Is there a `|` before a depth-0 `,`, `=`, `=>`, `if`, `:`, `;` or `in`?
        Pipe = 3 "PIPE",
        Assoc = 4 "ASSOC",
        SelfParam = 5 "SELF_PARAM",
        VisParen = 6 "VIS_PAREN",
        AfterFor = 7 "AFTER_FOR",
        /// Phase 2. The token after `..` starts an expression (set `b`; a `{` does not under `CTX_NOSTRUCT`).
        RangeRhs = 8 "RANGE_RHS",
        /// `pos == blkpos`.
        BlkDone = 9 "BLKDONE",
        /// `ctx & CTX_INLINE`.
        Inline = 10 "INLINE",
        /// `SWITCHX` classifier. Statement kind at pos (attributes skipped): 0 expression, 1 `let`, 2 item, 3 `;`,
        /// 4 macro statement, 5 `super let`.
        StmtKind = 11 "STMT_KIND",
        /// `SWITCHX` classifier. Path expression kind at pos: 0 plain path, 1 macro invocation `path ! delim`, 2
        /// struct literal (path then `{`, not under `CTX_NOSTRUCT`).
        PathKind = 12 "PATH_KIND",
        /// A path at pos is followed by `!` and an opening delimiter (a type position macro, not `T != x`).
        MacroPath = 13 "MACRO_PATH",
    }
}

/// Well-known set ids the shader relies on.
pub const SET_NONE: u16 = 0;
pub const SET_ANY: u16 = 1;
pub const SET_PATHSEG: u16 = 2;
pub const SET_RANGE_OPS: u16 = 3;
/// Classes that can begin an item (used to pick chunk boundaries).
pub const SET_ITEM_START: u16 = 4;
/// Classes that can only begin a new statement when they follow a `{..}` group (used to cut statement lists).
pub const SET_STMT_AFTER_BRACE: u16 = 5;
pub const FIRST_USER_SET: u16 = 6;

/// Entry points of a unit.
pub const ENTRY_FILE: u32 = 0;
pub const ENTRY_ITEMS: u32 = 1;
/// Body units (phase 2): entry `ENTRY_BODY_BASE + (kind - FN_BODY)` for the opaque node kinds `FN_BODY..=CONST_ARG`.
pub const ENTRY_BODY_BASE: u32 = 2;
/// Chunk units cut out of big groups by `OP_SPLITBODY`: statement lists, expression lists, match arms, struct
/// literal fields.
pub const ENTRY_STMTS: u32 = 7;
pub const ENTRY_ELEMS: u32 = 8;
pub const ENTRY_ARMS: u32 = 9;
pub const ENTRY_FIELDS: u32 = 10;
/// Branches of an `if` chain (`else if cond { .. }` and a final `else { .. }`) cut out by `OP_SPLITBODY` kind 4; the
/// unit's owner is the `E_IF` node.
pub const ENTRY_ELSE: u32 = 11;
/// Fragment units (macro expansion output parsed over a token range, no wrapper tokens; the unit's owner is the
/// expanded node): an item list is `ENTRY_ITEMS` (roots: items), a statement list `ENTRY_STMTS` (roots: statements,
/// `ENTRY_BODY_BASE`'s `CTX_TOP` aside), an expression `ENTRY_EXPR` (one root: the expression, parsed like a
/// constant initializer: `CONST_INIT` is the same entry), a pattern `ENTRY_PAT` and a type `ENTRY_TYPE` (one root
/// each). Every unit must consume all its tokens.
pub const ENTRY_EXPR: u32 = ENTRY_BODY_BASE + 1;
pub const ENTRY_PAT: u32 = 12;
pub const ENTRY_TYPE: u32 = 13;
pub const N_ENTRIES: usize = 16;

/// Jump table entry meaning `RET`.
pub const JT_RET: u32 = 0xFFFF;

/// Context register bits (`CALL` pushes it, `RET` restores it).
pub const CTX_MINP_MASK: u16 = 0xF;
/// Struct literals are not allowed (`if`/`while`/`match`/`for` heads).
pub const CTX_NOSTRUCT: u16 = 0x10;
/// Statement position: a block-like expression ends the statement.
pub const CTX_STMT: u16 = 0x20;
/// Inline bodies: array lengths, const arguments and const blocks inside types and patterns are parsed, not skipped.
pub const CTX_INLINE: u16 = 0x40;
/// Set on the block of a body unit itself: its contents are not queued as one more unit when they cannot be cut.
pub const CTX_TOP: u16 = 0x80;
/// A match arm's expression (with `CTX_STMT`): a brace macro call does not end it (`BLKMARK` with `a == 2`).
pub const CTX_ARM: u16 = 0x100;

/// Error codes written instead of a pc (`0xFFFF_FF04` is unused since phase 2: positions come from ancestor counts,
/// so any number of nodes may start at one token).
pub const ERR_STACK: u32 = 0xFFFF_FF01;
pub const ERR_POOL: u32 = 0xFFFF_FF02;
pub const ERR_QUEUE: u32 = 0xFFFF_FF03;
pub const ERR_EMPTY_NODE: u32 = 0xFFFF_FF05;
pub const ERR_EOF_NODE: u32 = 0xFFFF_FF06;
pub const ERR_SKIPG: u32 = 0xFFFF_FF07;
pub const ERR_ENTER: u32 = 0xFFFF_FF08;
pub const ERR_EXIT: u32 = 0xFFFF_FF09;
pub const ERR_SKIPX: u32 = 0xFFFF_FF0A;
pub const ERR_WRAP: u32 = 0xFFFF_FF0B;
/// Instruction budget exhausted (a grammar bug), or the command buffer's pool emptied: `ERR_FUEL | pc`. Fails the
/// parse (`Parser::check_fuel`), never a syntax error.
pub const ERR_FUEL: u32 = 0xFFF0_0000;

/// A unit's instruction budget (its fuel, GPU and CPU alike): `UNIT_FUEL_BASE + UNIT_FUEL_PER_TOKEN * tokens of its
/// range`, at most `UNIT_FUEL_MAX` (docs/GPU-SAFETY.md). The cap is new: a unit's budget used to grow without limit
/// with its range (a 100k-token unit could run 40M instructions, 9 s at 220 ns each); the rate is unchanged, so every
/// unit of fewer than 317 tokens gets the budget it had. The rate does not bound the command buffer (the pool does):
/// damaged input costs up to 369 instructions per token (the token soup of `tests/cpu_errors.rs`), real code at most
/// 27 (`concorde_front::replay` on the std bodies: 1,702 in one unit); the 6,000-term expression of
/// `concorde-front/tests/deep_nesting.rs` takes 54,269 in one unit.
pub const UNIT_FUEL_BASE: u32 = 4096;
pub const UNIT_FUEL_PER_TOKEN: u32 = 400;
pub const UNIT_FUEL_MAX: u32 = 1 << 17;
/// Steps (instructions and the steps of their scans) a unit takes before it prepays the rest from the command buffer's
/// pool (`ctl[CTL_POOL]`). None: every step comes from the pool (in runs that double, so a short unit prepays little),
/// so the pool alone bounds the buffer's throughput, however many units it runs (256 free steps a unit were 17.6M steps
/// for the 68.8k units of std's early batch, 18 ms in the load class, 73 in the conservative one).
pub const UNIT_FUEL_FREE: u32 = 0;
/// The largest run of steps a unit prepays at a time (runs double from 1 up to it): std's units pass took 9.0M of its
/// pool with runs up to `safety::CHUNK` (256), 7.5M up to 64.
pub const UNIT_FUEL_CHUNK: u32 = 64;
/// The pool of one command buffer, whatever its size (it grew with the input: 2^26 plus 32 per token, up to 2^31, 558 ms
/// at that limit). Measured (`CONCORDE_SYN_FUEL=1`, 2026-12-12): the std graph's two body batches take 3.8M and 1.7M,
/// the body passes over all of rust-src in one buffer (`tests/body_split.rs`) at most 19.8M, the 6,000-term expression
/// of `concorde-front/tests/deep_nesting.rs` 21.9M (its record chains: every record walks up to 6,000 links).
pub const POOL: u32 = 1 << 26;
/// Links one record chain walk (`syn_rec_pos`, `syn_deep_queue`) takes before it prepays from the pool (none: every
/// record of a buffer is a thread of five walks, and the pool alone bounds them), and the largest run it prepays at a
/// time (real chains are short).
pub const WALK_FREE: u32 = 0;
pub const WALK_CHUNK: u32 = 16;
/// The most links of one `syn_rec_pos` walk (it was the pool's record count: 2.3M links, 542 ms for one thread).
/// Measured: 15 on the std graph, 59 over all of rust-src; the 6,000-term expression of
/// `concorde-front/tests/deep_nesting.rs` makes a chain of 6,000.
pub const REC_WALK_MAX: u32 = 1 << 13;
/// The path budget of one command buffer: the steps (instructions and the steps of their scans) of the longest unit of
/// every parse level, added up over its levels (`ctl[CTL_PATH]`, `syn_parse_plan`). Bounds the buffer's latency, which
/// grew with its level count (a deep batch has 60 levels: 60 units at their cap in a row were 1.8 s). Measured
/// (`CONCORDE_SYN_FUEL=1`, 2026-12-12): the std graph's body batches 22,059 and 3,858; the header parse of all of
/// rust-src in one buffer 105,294, its body passes up to 132,051 (one unit's scan of a whole file is one step per token).
pub const PATH_MAX: u32 = 1 << 18;
/// The path budget of each command buffer of a deep batch (`Parser::deep_attempt`: the front's body batches), which
/// holds its units pass or some of its body passes (`deep::Layout::buffers`): std's early batch takes 15,086 in its
/// units pass and 6,973 in its body passes. 16.4 ms in the conservative class. A batch that needs more is parsed by the
/// CPU twin (`deep.rs`).
pub const DEEP_PATH: u32 = 1 << 15;
/// The pool of the command buffer of a deep batch's units pass (31.2 ms in the conservative class; std's early batch
/// takes 9.0M, 3.3x less) and of each command buffer of its body passes (8.7 ms; std's take 0.8M), armed again on the
/// GPU at the start of each (`syn_fuel_arm`, which keeps a drained one drained).
pub const DEEP_UNITS_POOL: u32 = 30 << 20;
pub const DEEP_POOL: u32 = 1 << 23;

/// Control words of a pass (`ctl`): 9 words (`CTL_QTAIL` .. `CTL_CHAIN`), then per command buffer of a deep batch but
/// the last what it took of its path budget and what was left of its pool (`syn_fuel_arm`), `CTL_SLOTS` of them.
pub const CTL_USED0: u32 = 9;
pub const CTL_SLOTS: u32 = 8;
pub const CTL_WORDS: usize = (CTL_USED0 + 2 * CTL_SLOTS) as usize;

/// `UNIT_FUEL_BASE + UNIT_FUEL_PER_TOKEN * range`, at most `UNIT_FUEL_MAX` (`range` wraps like the shader's `end - pos`).
pub const fn unit_fuel(range: u32) -> u32 {
    let r = if range > (UNIT_FUEL_MAX - UNIT_FUEL_BASE) / UNIT_FUEL_PER_TOKEN {
        (UNIT_FUEL_MAX - UNIT_FUEL_BASE) / UNIT_FUEL_PER_TOKEN
    } else {
        range
    };
    UNIT_FUEL_BASE + UNIT_FUEL_PER_TOKEN * r
}

/// `unit_fuel` without the cap, for a unit that is a whole file on a CPU thread (`cpu::FileParser`): the cap bounds a
/// GPU command buffer, and a whole-file unit of the header grammar takes about 1.5 instructions per token, so a capped
/// one ran out at about 89k tokens (core_arch's SVE `generated.rs` has 373k). Saturates at `u32::MAX`.
pub const fn unit_fuel_uncapped(range: u32) -> u32 {
    UNIT_FUEL_BASE.saturating_add(UNIT_FUEL_PER_TOKEN.saturating_mul(range))
}

pub const ERR_USER: u32 = 0xFFFF_0000;

/// Records per pool chunk.
pub const CHUNK: u32 = 16;

pub fn msl_defs() -> String {
    let mut s = Op::msl_defs();
    s.push_str(&Look::msl_defs());
    let errs = [
        ("STACK", ERR_STACK),
        ("POOL", ERR_POOL),
        ("QUEUE", ERR_QUEUE),
        ("EMPTY_NODE", ERR_EMPTY_NODE),
        ("EOF_NODE", ERR_EOF_NODE),
        ("SKIPG", ERR_SKIPG),
        ("ENTER", ERR_ENTER),
        ("EXIT", ERR_EXIT),
        ("SKIPX", ERR_SKIPX),
        ("WRAP", ERR_WRAP),
        ("FUEL", ERR_FUEL),
    ];
    for (n, v) in errs {
        s.push_str(&format!("#define ERR_{n} {v}u\n"));
    }
    s.push_str(&format!(
        "#define SETID_PATHSEG {SET_PATHSEG}u\n#define SETID_RANGE_OPS {SET_RANGE_OPS}u\n\
         #define SETID_ITEM_START {SET_ITEM_START}u\n#define SETID_STMT_AFTER_BRACE {SET_STMT_AFTER_BRACE}u\n"
    ));
    s.push_str(&format!(
        "#define ENTRY_FILE {ENTRY_FILE}u\n#define ENTRY_ITEMS {ENTRY_ITEMS}u\n#define CHUNK {CHUNK}u\n"
    ));
    s.push_str(&format!(
        "#define BODY_KIND_FIRST {}u\n#define BODY_KIND_LAST {}u\n#define ENTRY_BODY_BASE {ENTRY_BODY_BASE}u\n",
        crate::ast::FN_BODY,
        crate::ast::CONST_ARG
    ));
    s.push_str("#define CTL_QTAIL 0\n#define CTL_CHUNK 1\n#define CTL_OVERFLOW 2\n#define CTL_PROBE 3\n#define CTL_FUEL 4\n#define CTL_POOL 5\n");
    s.push_str("#define CTL_LVLMAX 6\n#define CTL_PATH 7\n#define CTL_CHAIN 8\n");
    s.push_str(&format!("#define CTL_USED0 {CTL_USED0}u\n#define CTL_SLOTS {CTL_SLOTS}u\n"));
    s.push_str(&format!(
        "#define UNIT_FUEL_BASE {UNIT_FUEL_BASE}u\n#define UNIT_FUEL_PER_TOKEN {UNIT_FUEL_PER_TOKEN}u\n\
         #define UNIT_FUEL_MAX {UNIT_FUEL_MAX}u\n#define UNIT_FUEL_FREE {UNIT_FUEL_FREE}u\n#define WALK_FREE {WALK_FREE}u\n\
         #define UNIT_FUEL_CHUNK {UNIT_FUEL_CHUNK}u\n\
         #define WALK_CHUNK {WALK_CHUNK}u\n#define REC_WALK_MAX {REC_WALK_MAX}u\n#define PATH_MAX {PATH_MAX}u\n"
    ));
    s.push_str(&format!("#define JT_RET {JT_RET}u\n"));
    s.push_str(&format!(
        "#define ENTRY_ELSE {ENTRY_ELSE}u\n#define ENTRY_STMTS {ENTRY_STMTS}u\n#define ENTRY_ELEMS {ENTRY_ELEMS}u\n\
         #define ENTRY_ARMS {ENTRY_ARMS}u\n#define ENTRY_FIELDS {ENTRY_FIELDS}u\n\
         #define ENTRY_PAT {ENTRY_PAT}u\n#define ENTRY_TYPE {ENTRY_TYPE}u\n\
         #define CTX_MINP_MASK {CTX_MINP_MASK}u\n#define CTX_NOSTRUCT {CTX_NOSTRUCT}u\n#define CTX_STMT {CTX_STMT}u\n\
         #define CTX_INLINE {CTX_INLINE}u\n#define CTX_TOP {CTX_TOP}u\n#define CTX_ARM {CTX_ARM}u\n"
    ));
    s.push_str(&crate::ast::msl_defs());
    s
}

pub fn enc(op: Op, a: u16, b: u16, t: u32, c: u16) -> [u32; 2] {
    debug_assert!(a < 4096 && b < 4096 && c < 4096 && t < (1 << 20));
    [op as u32 | (a as u32) << 8 | (b as u32) << 20, t | (c as u32) << 20]
}
