//! The MSL header: every constant of `consts` as a `#define`, after concorde-resolve's own header.

use crate::consts::*;
use crate::fuel::FuelOpts;
use concorde_syntax::ast;

/// `#define`s of everything above, after concorde-resolve's header (AST kinds, `Res` classes, def kinds, flags), with
/// the fuel options of the environment (`FuelOpts::from_env`).
pub fn msl_header() -> String {
    msl_header_with(&FuelOpts::from_env())
}

/// `msl_header` with the given fuel options (the loop sites and their budgets, `fuel.rs`).
pub fn msl_header_with(opts: &FuelOpts) -> String {
    let mut s = concorde_resolve::consts::msl_header();
    s.push_str(&crate::fuel::defines(opts));
    let mut def = |name: &str, v: u64| s.push_str(&format!("#define {name} {v}u\n"));
    macro_rules! defs {
        ($pfx:literal, $m:path => $($id:ident),+ $(,)?) => {
            $({ use $m as m; def(concat!($pfx, stringify!($id)), m::$id as u64); })+
        };
    }
    def("UNSET", UNSET as u64);
    def("ATTR_TARGET_FEATURE", attr::TARGET_FEATURE as u64);
    def("SYM_TRUE", concorde_lex::sym::KW_TRUE as u64);
    def("SYM_FALSE", concorde_lex::sym::KW_FALSE as u64);
    {
        use concorde_lex::sym as sy;
        for (n, v) in [
            ("I8", sy::S_I8), ("I16", sy::S_I16), ("I32", sy::S_I32), ("I64", sy::S_I64), ("I128", sy::S_I128),
            ("ISIZE", sy::S_ISIZE), ("U8", sy::S_U8), ("U16", sy::S_U16), ("U32", sy::S_U32), ("U64", sy::S_U64),
            ("U128", sy::S_U128), ("USIZE", sy::S_USIZE),
        ] {
            def(&format!("SYM_{n}"), v as u64);
        }
    }
    def("CONST_TAG", CONST_TAG as u64);
    def("EMPTY_LIST", EMPTY_LIST as u64);
    for (i, n) in tk::NAMES.iter().enumerate().skip(1) {
        def(&format!("TK_{}", n.to_uppercase()), i as u64);
    }
    defs!("TF_", tf => HAS_PARAM, HAS_PROJ, HAS_ERROR, HAS_INFER, HAS_OPAQUE, HAS_UNSUPPORTED, HAS_FREE_ALIAS);
    for (i, n) in err::NAMES.iter().enumerate() {
        def(&format!("ERR_{}", n.to_uppercase().replace('-', "_")), i as u64);
    }
    defs!("TY_", ty => BOOL, CHAR, STR, NEVER, INT0, UINT0, FLOAT0, ERROR, UNIT, SELF_PARAM, ERR0);
    defs!("FNH_", fnh => UNSAFE, VARIADIC, ABI_SHIFT);
    defs!("CK_", ck => VALUE, PARAM, UNEVAL, ERROR);
    defs!("A_", ast =>
        F_CONST, F_ASYNC, F_UNSAFE, F_SAFE, F_EXTERN, F_DEFAULT, F_HAS_RET, F_VARIADIC, F_TYPED, F_REF, F_SELF_MUT,
        F_PTR_MUT, F_NEG, F_MUT, F_HAS_TYPE, F_MAYBE, F_AUTO, F_HAS_BODY, F_HAS_INIT, F_FINAL, F_PAREN_ARGS, F_ANGLE,
        F_BOUND_NEG, F_TILDE_CONST, F_BRACKET_CONST, F_BOUND_CONST, F_ASSOC_BOUND, F_HAS_ARGS,
    );
    defs!("OP_", op =>
        NEVER, INFER, PAREN, REF, PTR, SLICE, TUPLE, ARRAY, FN_PTR, PATH, ARRAY_LEN, CONST_ARG, UNSUPPORTED, SIG,
        SELF_PARAM, TRAITREF, BOUND, PAREN_SEG, ASSOC_SELF, DYN,
    );
    // ABI strings (code i is `ABI_TEXT[ABI_OFF[i]..ABI_OFF[i + 1]]`) and the lang items found by name.
    let abis = &ABI_NAMES[..ABI_NAMES.len() - 1];
    s.push_str(&format!("{}#define N_ABI {}u\n", text_table("ABI", abis), abis.len()));
    s.push_str(&format!("{}#define N_LANG_FIND {}u\n", text_table("LANG", &LANG_FIND), LANG_FIND.len()));
    s
}

/// `constant uchar {name}_TEXT[]` with the strings back to back and `constant uint {name}_OFF[]` with their starts
/// and the end.
fn text_table(name: &str, strs: &[&str]) -> String {
    let (mut text, mut off) = (Vec::new(), vec![0usize]);
    for n in strs {
        text.extend_from_slice(n.as_bytes());
        off.push(text.len());
    }
    let join = |v: Vec<String>| v.join(",");
    format!(
        "constant uchar {name}_TEXT[] = {{{}}};\nconstant uint {name}_OFF[] = {{{}}};\n",
        join(text.iter().map(|b| b.to_string()).collect()),
        join(off.iter().map(|b| b.to_string()).collect())
    )
}

/// The preseeded type entries `(kind, a, b, flags)` in id order (ids 1..N_PRESEEDED).
pub fn preseeded() -> Vec<[u32; 4]> {
    let mut v = vec![[tk::BOOL, 0, 0, 0], [tk::CHAR, 0, 0, 0], [tk::STR, 0, 0, 0], [tk::NEVER, 0, 0, 0]];
    for i in 0..6 {
        v.push([tk::INT, i, 0, 0]);
    }
    for i in 0..6 {
        v.push([tk::UINT, i, 0, 0]);
    }
    for i in 0..4 {
        v.push([tk::FLOAT, i, 0, 0]);
    }
    v.push([tk::ERROR, err::REAL, 0, tf::HAS_ERROR]);
    v.push([tk::TUPLE, EMPTY_LIST, 0, 0]);
    v.push([tk::PARAM, 0, concorde_lex::sym::KW_SELF_UPPER, tf::HAS_PARAM]);
    for r in 1..err::NAMES.len() as u32 {
        v.push([tk::ERROR, r, 0, tf::HAS_ERROR | tf::HAS_UNSUPPORTED]);
    }
    v
}
