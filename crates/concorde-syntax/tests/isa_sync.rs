//! The opcode and lookahead enums of `src/isa.rs` are the one definition the assembler, the CPU interpreter and the
//! shader's `#define`s are made from. What the macro cannot see is the shader's own `switch`: this checks that every
//! opcode and lookahead id has a `case` there (an unhandled one would fall into `default: FAIL(ERR_STACK)`), and that
//! the shader names no `OP_*` / `X_*` the enums do not define.

use concorde_syntax::isa::{Look, Op, msl_defs};

const SHADERS: [(&str, &str); 3] = [
    ("parse.metal", include_str!("../shaders/parse.metal")),
    ("parse_look.metal", include_str!("../shaders/parse_look.metal")),
    ("parse_split.metal", include_str!("../shaders/parse_split.metal")),
];

fn all_shader_text() -> String {
    SHADERS.iter().map(|(_, s)| *s).collect::<Vec<_>>().join("\n")
}

/// Identifiers in `text` that start with `prefix` followed by an uppercase letter.
fn names_with_prefix(text: &str, prefix: &str) -> std::collections::BTreeSet<String> {
    let mut out = std::collections::BTreeSet::new();
    for (at, _) in text.match_indices(prefix) {
        let before = text[..at].chars().next_back();
        if before.is_some_and(|c| c.is_alphanumeric() || c == '_') {
            continue;
        }
        let name: String = text[at + prefix.len()..]
            .chars()
            .take_while(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || *c == '_')
            .collect();
        if !name.is_empty() {
            out.insert(name);
        }
    }
    out
}

#[test]
fn every_opcode_has_a_case_in_the_interpreter_switch() {
    let parse = SHADERS[0].1;
    for op in Op::ALL {
        let case = format!("case OP_{}:", op.msl_name());
        assert!(
            parse.contains(&case),
            "parse.metal has no `{case}` for {op:?}: implement it in the shader and in cpu/exec.rs"
        );
    }
}

#[test]
fn every_lookahead_is_handled_by_the_shader() {
    let look = SHADERS[1].1;
    let parse = SHADERS[0].1;
    for l in Look::ALL {
        let name = format!("X_{}", l.msl_name());
        // Predicates are `case`s of `lookahead`; classifiers are chosen by `OP_SWITCHX`.
        assert!(look.contains(&format!("case {name}:")) || parse.contains(&name), "no shader code for {name}");
    }
}

#[test]
fn the_shader_names_only_defined_codes() {
    let text = all_shader_text();
    let ops: std::collections::BTreeSet<String> = Op::ALL.iter().map(|o| o.msl_name().to_string()).collect();
    let looks: std::collections::BTreeSet<String> = Look::ALL.iter().map(|l| l.msl_name().to_string()).collect();
    for name in names_with_prefix(&text, "OP_") {
        assert!(ops.contains(&name), "the shader uses OP_{name}, which isa.rs does not define");
    }
    for name in names_with_prefix(&text, "X_") {
        assert!(looks.contains(&name), "the shader uses X_{name}, which isa.rs does not define");
    }
}

#[test]
fn defines_are_generated_from_the_enums() {
    let defs = msl_defs();
    for op in Op::ALL {
        assert!(defs.contains(&format!("#define OP_{} {}u\n", op.msl_name(), *op as u8)));
    }
    for l in Look::ALL {
        assert!(defs.contains(&format!("#define X_{} {}u\n", l.msl_name(), *l as u8)));
    }
    assert_eq!(Op::from_raw(Op::Path as u8), Some(Op::Path));
    assert_eq!(Op::from_raw(0), None);
    assert_eq!(Look::from_raw(Look::MacroPath as u8), Some(Look::MacroPath));
}
