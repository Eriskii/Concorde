//! The bytecode of compiled macros. One definition, run by the Rust interpreters (`matcher`, `plan`) and by the
//! Metal kernels (`shaders/*.metal`, which get these constants through `msl_defs`).
//!
//! An instruction is `[w0, a, b, c]` with `w0 = op | flags << 8`. Three families share the code array:
//!
//! * matcher ops (`M_*`): a Thompson NFA over glued tokens, run in lockstep like rustc's macro parser;
//! * transcriber ops (`T_*`): a straight-line program with counted loops, run per expansion to produce a plan;
//! * plan ops (`P_*`): the result of the transcriber, a list of token copies that the write kernel executes in
//!   parallel (they are not stored in the code array).

pub type Ins = [u32; 4];

pub fn ins(op: u32, flags: u32, a: u32, b: u32, c: u32) -> Ins {
    [op | flags << 8, a, b, c]
}
pub fn op(i: &Ins) -> u32 {
    i[0] & 0xFF
}
pub fn flags(i: &Ins) -> u32 {
    i[0] >> 8
}

// Matcher ops. Every consuming op takes one glued token (`tok::glue_len`).
/// Identifier equal to symbol `a`; `b` = 1 for a raw identifier.
pub const M_TOKI: u32 = 1;
/// Literal token equal in kind and text to the def token `a`.
pub const M_TOKL: u32 = 2;
/// Lifetime with symbol `a`.
pub const M_TOKLT: u32 = 3;
/// Punctuation: first char `a`, glued length `b`, following chars `c = c1 | c2 << 8`.
pub const M_TOKP: u32 = 4;
/// Opening / closing delimiter of kind `a` (0 paren, 1 bracket, 2 brace), not an invisible one.
pub const M_OPEN: u32 = 5;
pub const M_CLOSE: u32 = 6;
/// Fragment: binding `a`, fragment kind `b`.
pub const M_FRAG: u32 = 7;
pub const M_SPLIT: u32 = 8;
pub const M_JMP: u32 = 9;
/// Start of an iteration of repetition `a` (logged).
pub const M_ITER: u32 = 10;
pub const M_END: u32 = 11;

// Fragment kinds.
pub const FK_IDENT: u32 = 0;
pub const FK_LIFETIME: u32 = 1;
pub const FK_TT: u32 = 2;
pub const FK_BLOCK: u32 = 3;
pub const FK_LITERAL: u32 = 4;
pub const FK_VIS: u32 = 5;
pub const FK_META: u32 = 6;
pub const FK_PATH: u32 = 7;
pub const FK_TY: u32 = 8;
pub const FK_PAT: u32 = 9;
pub const FK_PAT_PARAM: u32 = 10;
pub const FK_EXPR: u32 = 11;
pub const FK_EXPR_2021: u32 = 12;
pub const FK_STMT: u32 = 13;
pub const FK_ITEM: u32 = 14;
/// `guard` (`macro_guard_matcher`): `if` and a match guard's condition (let chains included).
pub const FK_GUARD: u32 = 15;
pub const FRAG_NAMES: [&str; 16] = [
    "ident",
    "lifetime",
    "tt",
    "block",
    "literal",
    "vis",
    "meta",
    "path",
    "ty",
    "pat",
    "pat_param",
    "expr",
    "expr_2021",
    "stmt",
    "item",
    "guard",
];

// Transcriber ops.
/// Copy def tokens `a..a+b` of context class `c`.
pub const T_COPY: u32 = 20;
/// Substitute binding `a`.
pub const T_VAR: u32 = 21;
/// Repetition: `a` = pc of the matching `T_REPEND`, `b` = separator def token (or NONE), `c` = number of `T_RV`
/// words that follow (the bindings that decide the count); the body starts after them.
pub const T_REP: u32 = 22;
pub const T_RV: u32 = 23;
/// End of a repetition body; `a` = pc of the first body instruction.
pub const T_REPEND: u32 = 24;
/// `$crate`, context class `a`.
pub const T_CRATE: u32 = 25;
/// `${index(a)}`, `${len(a)}`; `${count(binding a, depth b)}`.
pub const T_IDX: u32 = 26;
pub const T_LEN: u32 = 27;
pub const T_COUNT: u32 = 28;
/// `${concat(..)}`: def tokens `a..a+b`; needs the host (new symbols or text).
pub const T_CONCAT: u32 = 29;
pub const T_END: u32 = 30;
/// Start of a *deferrable region*: the `a` instructions that follow (`T_COPY` of the opening brace, the contents,
/// `T_COPY` of the closing brace) produce the body `{ .. }` of a function written literally in an item-position
/// template. `b`, `c` = def tokens of the two braces, `flags` = `open_class | close_class << 12`. A transcriber that
/// defers (`plan::Defer`) emits the two braces only and records where to resume; every other executor (the Metal
/// kernels, the eager CPU path) treats the op as a no-op and so produces the body in place.
pub const T_BODY: u32 = 31;

// Plan ops (`[w0, a, b, c]`, `w0 = op | extra << 8`).
/// Copy tokens `a..a+b` from the macro definition, output context `c`.
pub const P_COPY_DEF: u32 = 1;
/// Copy tokens `a..a+b` from the invocation (context kept).
pub const P_COPY_ARG: u32 = 2;
/// One synthesized token: kind = `w0 >> 8 & 255`, flags = `w0 >> 16 & 255`, span `a..b`, `aux` = `c`; output
/// context in the next word of the plan record (see `plan`).
pub const P_EMIT: u32 = 3;

// Where the invocation's fragment wrapper tokens go.
pub const WRAP_NONE: u32 = 0;

pub const NO_PC: u32 = u32::MAX;
pub const MAX_DEPTH: usize = 8;
pub const MAX_REPS: usize = 64;
pub const MAX_BINDINGS: usize = 128;
pub const ARM_MAX_PC: usize = 1024;

// Match status codes.
pub const MS_OK: u32 = 0;
pub const MS_FAIL: u32 = 1;
pub const MS_AMBIG: u32 = 2;
pub const MS_OVER_THREADS: u32 = 3;
pub const MS_OVER_LOG: u32 = 4;
pub const MS_BAD_PROGRAM: u32 = 5;

// Plan status codes.
pub const PS_OK: u32 = 0;
pub const PS_NEEDS_HOST: u32 = 1;
pub const PS_OVER_OPS: u32 = 2;
pub const PS_OVER_TABLES: u32 = 3;
pub const PS_BAD_REPEAT: u32 = 4;
pub const PS_DEPTH: u32 = 5;
pub const PS_FUEL: u32 = 6;

/// Log events. `[prev, tag << 24 | id, lo, hi]`.
pub const EV_ITER: u32 = 1;
pub const EV_FRAG: u32 = 2;
pub const LOG_NIL: u32 = u32::MAX;

pub fn msl_defs() -> String {
    let mut s = String::new();
    let mut d = |n: &str, v: u32| s.push_str(&format!("#define {n} {v}u\n"));
    for (n, v) in [
        ("M_TOKI", M_TOKI),
        ("M_TOKL", M_TOKL),
        ("M_TOKLT", M_TOKLT),
        ("M_TOKP", M_TOKP),
        ("M_OPEN", M_OPEN),
        ("M_CLOSE", M_CLOSE),
        ("M_FRAG", M_FRAG),
        ("M_SPLIT", M_SPLIT),
        ("M_JMP", M_JMP),
        ("M_ITER", M_ITER),
        ("M_END", M_END),
        ("FK_IDENT", FK_IDENT),
        ("FK_LIFETIME", FK_LIFETIME),
        ("FK_TT", FK_TT),
        ("FK_BLOCK", FK_BLOCK),
        ("FK_LITERAL", FK_LITERAL),
        ("FK_VIS", FK_VIS),
        ("FK_META", FK_META),
        ("FK_PATH", FK_PATH),
        ("FK_TY", FK_TY),
        ("FK_PAT", FK_PAT),
        ("FK_PAT_PARAM", FK_PAT_PARAM),
        ("FK_EXPR", FK_EXPR),
        ("FK_EXPR_2021", FK_EXPR_2021),
        ("FK_STMT", FK_STMT),
        ("FK_ITEM", FK_ITEM),
        ("FK_GUARD", FK_GUARD),
        ("T_COPY", T_COPY),
        ("T_VAR", T_VAR),
        ("T_REP", T_REP),
        ("T_RV", T_RV),
        ("T_REPEND", T_REPEND),
        ("T_CRATE", T_CRATE),
        ("T_IDX", T_IDX),
        ("T_LEN", T_LEN),
        ("T_COUNT", T_COUNT),
        ("T_CONCAT", T_CONCAT),
        ("T_END", T_END),
        ("T_BODY", T_BODY),
        ("P_COPY_DEF", P_COPY_DEF),
        ("P_COPY_ARG", P_COPY_ARG),
        ("P_EMIT", P_EMIT),
        ("NO_PC", NO_PC),
        ("MAX_DEPTH", MAX_DEPTH as u32),
        ("MAX_REPS", MAX_REPS as u32),
        ("MAX_BINDINGS", MAX_BINDINGS as u32),
        ("ARM_MAX_PC", ARM_MAX_PC as u32),
        ("MS_OK", MS_OK),
        ("MS_FAIL", MS_FAIL),
        ("MS_AMBIG", MS_AMBIG),
        ("MS_OVER_THREADS", MS_OVER_THREADS),
        ("MS_OVER_LOG", MS_OVER_LOG),
        ("MS_BAD_PROGRAM", MS_BAD_PROGRAM),
        ("PS_OK", PS_OK),
        ("PS_NEEDS_HOST", PS_NEEDS_HOST),
        ("PS_OVER_OPS", PS_OVER_OPS),
        ("PS_OVER_TABLES", PS_OVER_TABLES),
        ("PS_BAD_REPEAT", PS_BAD_REPEAT),
        ("PS_DEPTH", PS_DEPTH),
        ("PS_FUEL", PS_FUEL),
        ("EV_ITER", EV_ITER),
        ("EV_FRAG", EV_FRAG),
        ("LOG_NIL", LOG_NIL),
        ("TK_NONE", crate::tok::NONE),
        ("TK_DOLLAR_CRATE", crate::tok::DOLLAR_CRATE),
        ("F_INVIS", crate::tok::F_INVIS as u32),
        ("F_JOINT", crate::tok::F_JOINT as u32),
        ("F_RAW", crate::tok::F_RAW as u32),
        ("F_ALONE", crate::tok::F_ALONE as u32),
        ("PF_ALONE", crate::plan::PF_ALONE),
        ("EXT_BASE", crate::tok::EXT_BASE),
        ("NUM_TEXTS", crate::tok::NUM_TEXTS),
        ("K_IDENT", 0),
        ("K_LIFETIME", 1),
        ("K_LIT_INT", 2),
        ("K_LIT_STR", 6),
        ("K_PUNCT", 12),
        ("K_OPEN_PAREN", 13),
        ("K_CLOSE_PAREN", 14),
        ("K_OPEN_BRACKET", 15),
        ("K_CLOSE_BRACKET", 16),
        ("K_OPEN_BRACE", 17),
        ("K_CLOSE_BRACE", 18),
        ("K_DOC", 19),
        ("NO_SYM", crate::tok::NO_SYM),
    ] {
        d(n, v);
    }
    for (i, name) in concorde_lex::sym::PRESEEDED.iter().enumerate() {
        let id = match *name {
            "self" => "SELF_LOWER".to_string(),
            "Self" => "SELF_UPPER".to_string(),
            "_" => "UNDERSCORE".to_string(),
            "$crate" => "DOLLAR_CRATE".to_string(),
            n => n.to_uppercase(),
        };
        s.push_str(&format!("#define SYM_{id} {i}u\n"));
    }
    s
}
