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

/// The WGSL header: every `#define` and text table of [`msl_header_with`] as WGSL `const` declarations, plus the
/// shader-local constants derived from this crate's Rust constants. Uses the same Rust constant lists as the MSL
/// header so the two cannot drift.
pub fn wgsl_header_with(opts: &FuelOpts) -> String {
    let msl = msl_header_with(opts);
    let mut out = String::new();
    let mut seen = std::collections::HashSet::new();
    for line in msl.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("#define ") {
            let mut it = rest.split_whitespace();
            let Some(name) = it.next() else { continue };
            let val = it.next().unwrap_or("0").trim_end_matches('u');
            if !seen.insert(name.to_string()) {
                continue;
            }
            let v = if let Some(hex) = val.strip_prefix("0x").or_else(|| val.strip_prefix("0X")) {
                u64::from_str_radix(hex, 16).unwrap_or(0)
            } else {
                val.parse::<u64>().unwrap_or(0)
            };
            out.push_str(&format!("const {name}: u32 = 0x{:X}u;\n", v as u32));
        } else if let Some(rest) = line.strip_prefix("constant ") {
            let Some(eq) = rest.find('=') else { continue };
            let lhs = rest[..eq].trim();
            let Some(name) = lhs.split_whitespace().last() else { continue };
            let name = name.trim_end_matches("[]");
            let rhs = rest[eq + 1..].trim().trim_end_matches(';').trim();
            let Some(inner) = rhs.strip_prefix('{').and_then(|s| s.strip_suffix('}')) else { continue };
            let vals: Vec<&str> = inner.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
            let n = vals.len();
            out.push_str(&format!("const {name}: array<u32, {n}> = array<u32, {n}>("));
            for (i, v) in vals.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                let num = v.parse::<u64>().unwrap_or(0);
                out.push_str(&format!("0x{:X}u", num as u32));
            }
            out.push_str(");\n");
        }
    }
    out.push_str(&format!("const LK: u32 = {}u;\n", crate::LK));
    out.push_str(&format!("const ROW_SLACK: u32 = {}u;\n", crate::ROW_SLACK));
    out.push_str(&format!("const N_ATTR: u32 = {}u;\n", crate::consts::attr::NAMES.len()));
    out.push_str(&format!("const SYM_OUTPUT: u32 = {}u;\n", crate::consts::attr::SYM_OUTPUT));
    out.push_str(
        "const NO_REQ: u32 = 0xFFFFFFFFu;\nconst EMPTY_REF: u32 = 0xFFFFFFFFu;\nconst NEWBIT: u32 = 0x80000000u;\n\
         const TOK_IDENT: u32 = 0u;\nconst TOK_LIT_INT: u32 = 2u;\nconst TOK_LIT_CHAR: u32 = 4u;\n\
         const TOK_LIT_STR: u32 = 6u;\nconst TOK_PUNCT: u32 = 12u;\n",
    );
    out.push_str(&format!("const SIMP_BLANKET: u32 = 0x{:X}u;\n", crate::index::SIMP_BLANKET));
    for (name, v) in [
        ("IF_NEG", crate::index::iflag::NEG),
        ("IF_DEFAULT_IMPL", crate::index::iflag::DEFAULT_IMPL),
        ("IF_DEFAULT_ITEMS", crate::index::iflag::DEFAULT_ITEMS),
        ("IF_UNSAFE", crate::index::iflag::UNSAFE),
        ("IF_CONST", crate::index::iflag::CONST),
        ("IF_TRAIT", crate::index::iflag::TRAIT),
        ("IF_ERROR", crate::index::iflag::ERROR),
    ] {
        out.push_str(&format!("const {name}: u32 = {}u;\n", v));
    }
    out.push_str(&format!("const PK_TRAIT: u32 = {}u;\n", crate::consts::pk::TRAIT));
    out.push_str(&format!("const PK_PROJ: u32 = {}u;\n", crate::consts::pk::PROJ));
    out.push_str(&format!("const PK_CONST: u32 = {}u;\n", crate::consts::pk::CONST));
    out.push_str(&format!("const PK_HOST: u32 = {}u;\n", crate::consts::pk::HOST));
    out.push_str(&format!("const BND_R: u32 = 0x{:X}u;\n", crate::binder::R));
    out.push_str(&format!("const BND_R_BOUND: u32 = 0x{:X}u;\n", crate::binder::R_BOUND));
    out.push_str(&format!("const BND_MAX_E: u32 = {}u;\n", crate::binder::MAX_ENTRIES));
    out.push_str(&format!("const BND_MAX_S: u32 = {}u;\n", crate::binder::MAX_STEPS));
    out.push_str(&format!("const BND_OVERFLOW: u32 = 0x{:X}u;\n", crate::binder::OVERFLOW));
    out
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
