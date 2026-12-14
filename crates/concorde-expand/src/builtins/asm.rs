//! Real AArch64 inline `asm!` expansion (`BI_ASM`).
//!
//! Parses Rust `asm!(templates..., operands..., options(...))`, allocates physical ARM64 registers `0..8` per class
//! (`Reg` = `x0..x7`/`w0..w7`, `Vreg` = `v0..v7`/`h`/`s`/`d`/`q`), substitutes `{...}` placeholders, assembles each
//! instruction line into its exact 32-bit AArch64 machine word, records the [`InlineAsm`] in `Expander::inline_asms`,
//! and emits the marker block `{ let __concorde_asm_id: usize = idx; let _ = (...); out = ...; }` that
//! `concorde-lower` lowers to real inline-asm MIR.
//!
//! Zero-operand `nop`/empty templates (such as `core_arch`'s `asm!("nop", options(nomem, nostack, preserves_flags))`)
//! emit 0 tokens without recording an entry, keeping `std`'s front digest unchanged.

use super::lit::arg_string;
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsmRegClass {
    /// General-purpose register (`x0..x7` / `w0..w7`).
    Reg,
    /// FP/SIMD register (`v0..v7` / `b`/`h`/`s`/`d`/`q`).
    Vreg,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AsmIn {
    pub class: AsmRegClass,
    /// Physical register index `0..8` encoded into `InlineAsm::insns`.
    pub reg: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AsmOut {
    pub class: AsmRegClass,
    /// Physical register index `0..8` encoded into `InlineAsm::insns`.
    pub reg: u8,
    /// `true` for `out(..) _` / `lateout(..) _` / `inout(..) x => _`.
    pub discard: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InlineAsm {
    /// 32-bit AArch64 machine words in execution order.
    pub insns: Vec<u32>,
    /// 1-to-1 with `&(<in_i>)` in the emitted marker block.
    pub inputs: Vec<AsmIn>,
    /// Non-discard entries are 1-to-1 with `<out_j> = ...` statements in the emitted marker block.
    pub outputs: Vec<AsmOut>,
    pub noreturn: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Dir {
    In,
    Out,
    InOut,
    Const,
}

struct ParsedOp {
    name: Option<String>,
    dir: Dir,
    class: AsmRegClass,
    explicit_reg: Option<u8>,
    reg: u8,
    const_val: Option<String>,
    in_expr: Option<(usize, usize)>,
    out_expr: Option<(usize, usize)>,
    discard: bool,
}

fn strip_invis(ex: &Expander, mut lo: usize, mut hi: usize) -> (usize, usize) {
    while hi > lo + 1 && ex.toks.flags[lo] & F_INVIS != 0 && ex.toks.flags[hi - 1] & F_INVIS != 0 {
        lo += 1;
        hi -= 1;
    }
    (lo, hi)
}

fn is_template_arg(ex: &Expander, lo: usize, hi: usize) -> bool {
    let (lo, hi) = strip_invis(ex, lo, hi);
    if lo >= hi {
        return false;
    }
    let t = &ex.toks;
    if hi == lo + 1 && matches!(t.kind[lo], kind::LIT_STR | kind::LIT_RAW_STR) {
        return true;
    }
    // Nested eager macro call such as `concat!(...)` or `::core::concat!(...)`.
    let mut i = lo;
    if i + 1 < hi && t.kind[i] == kind::PUNCT && t.aux[i] == b':' as u32 && t.aux[i + 1] == b':' as u32 {
        i += 2;
    }
    while i < hi && t.kind[i] == kind::IDENT {
        i += 1;
        if i + 1 < hi && t.kind[i] == kind::PUNCT && t.aux[i] == b':' as u32 && t.aux[i + 1] == b':' as u32 {
            i += 2;
        } else {
            break;
        }
    }
    i + 2 < hi
        && t.kind[i] == kind::PUNCT
        && t.aux[i] == b'!' as u32
        && kind::is_open(t.kind[i + 1])
        && group_end(&t.view(), i + 1, hi) == hi - 1
}

fn is_eq_punct(t: &Toks, i: usize, hi: usize) -> bool {
    i < hi
        && t.kind[i] == kind::PUNCT
        && t.aux[i] == b'=' as u32
        && !(i + 1 < hi
            && t.kind[i + 1] == kind::PUNCT
            && (t.aux[i + 1] == b'>' as u32 || t.aux[i + 1] == b'=' as u32))
}

fn find_fat_arrow(t: &Toks, lo: usize, hi: usize) -> Option<usize> {
    let mut i = lo;
    let mut depth = 0usize;
    while i < hi {
        let k = t.kind[i];
        if kind::is_open(k) {
            depth += 1;
        } else if kind::is_close(k) {
            depth = depth.saturating_sub(1);
        } else if depth == 0
            && k == kind::PUNCT
            && t.aux[i] == b'=' as u32
            && i + 1 < hi
            && t.kind[i + 1] == kind::PUNCT
            && t.aux[i + 1] == b'>' as u32
        {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn parse_explicit_reg(s: &str) -> Result<(AsmRegClass, u8), String> {
    let b = s.as_bytes();
    if b.len() < 2 {
        return Err(format!("unsupported asm! explicit register `\"{s}\"`"));
    }
    let class = match b[0].to_ascii_lowercase() {
        b'x' | b'w' => AsmRegClass::Reg,
        b'v' | b'b' | b'h' | b's' | b'd' | b'q' => AsmRegClass::Vreg,
        _ => return Err(format!("unsupported asm! explicit register `\"{s}\"`")),
    };
    let n: u8 = s[1..].parse().map_err(|_| format!("unsupported asm! explicit register `\"{s}\"`"))?;
    if n >= 8 {
        return Err(format!("unsupported asm! explicit register `\"{s}\"` (only registers 0..8 supported)"));
    }
    Ok((class, n))
}

fn parse_reg_spec(ex: &Expander, lo: usize, hi: usize) -> Result<(AsmRegClass, Option<u8>), String> {
    let (lo, hi) = strip_invis(ex, lo, hi);
    if hi != lo + 1 {
        return Err("invalid asm! register specification".into());
    }
    let t = &ex.toks;
    match t.kind[lo] {
        kind::IDENT => match ex.sym_text(t.aux[lo]).as_str() {
            "reg" => Ok((AsmRegClass::Reg, None)),
            "vreg" | "sreg" | "dreg" | "qreg" | "preg" => Ok((AsmRegClass::Vreg, None)),
            other => Err(format!("unsupported asm! register class `{other}`")),
        },
        kind::LIT_STR | kind::LIT_RAW_STR => {
            let raw = ex.src.text(t.lo[lo], t.hi[lo]).to_vec();
            let s = unquote(&raw, t.kind[lo]).ok_or_else(|| "bad register string literal".to_string())?;
            let (class, reg) = parse_explicit_reg(&s)?;
            Ok((class, Some(reg)))
        }
        _ => Err("invalid asm! register specification".into()),
    }
}

fn is_wildcard(ex: &Expander, lo: usize, hi: usize) -> bool {
    let (lo, hi) = strip_invis(ex, lo, hi);
    hi == lo + 1 && ex.toks.kind[lo] == kind::IDENT && ex.sym_text(ex.toks.aux[lo]) == "_"
}

/// Expands `asm!(...)` (`BI_ASM`): parses templates and operands, assembles AArch64 instructions, records
/// [`InlineAsm`] in `ex.inline_asms`, and emits the marker block directly into `ex.toks` (taking 0 hygiene contexts,
/// matching `builtin_ctxs(BI_ASM) == 0`).
pub fn expand(ex: &mut Expander, _m: u32, call: &Call) -> Result<(), String> {
    let (lo, hi) = call.args;
    let parts = split_commas(&ex.toks, lo, hi);
    if parts.is_empty() {
        return Err("asm! requires at least a template string".into());
    }

    let mut templates = Vec::new();
    let mut idx = 0;
    while idx < parts.len() && is_template_arg(ex, parts[idx].0, parts[idx].1) {
        templates.push(arg_string(ex, call, parts[idx].0, parts[idx].1)?);
        idx += 1;
    }
    if templates.is_empty() {
        return Err("asm! requires at least a template string".into());
    }

    let mut ops: Vec<ParsedOp> = Vec::new();
    let mut noreturn = false;
    let mut is_raw = false;

    for &(a, b) in &parts[idx..] {
        let (a, b) = strip_invis(ex, a, b);
        if a >= b {
            continue;
        }
        let t = &ex.toks;
        if t.kind[a] != kind::IDENT {
            return Err("expected asm! operand or `options(...)`".into());
        }
        let first = ex.sym_text(t.aux[a]);

        if first == "options" && a + 1 < b && t.kind[a + 1] == kind::OPEN_PAREN {
            let close = group_end(&t.view(), a + 1, b);
            for (oa, ob) in split_commas(t, a + 2, close) {
                let (oa, ob) = strip_invis(ex, oa, ob);
                if oa >= ob {
                    continue;
                }
                if ob != oa + 1 || t.kind[oa] != kind::IDENT {
                    return Err("invalid asm! option".into());
                }
                match ex.sym_text(t.aux[oa]).as_str() {
                    "noreturn" => noreturn = true,
                    "raw" => is_raw = true,
                    "pure" | "nomem" | "readonly" | "preserves_flags" | "nostack" | "att_syntax" | "may_unwind" => {}
                    other => return Err(format!("unknown asm! option `{other}`")),
                }
            }
            continue;
        }
        if first == "clobber_abi" && a + 1 < b && t.kind[a + 1] == kind::OPEN_PAREN {
            continue;
        }

        let (name, p) = if is_eq_punct(t, a + 1, b) {
            if a + 2 >= b || t.kind[a + 2] != kind::IDENT {
                return Err("expected asm! operand direction after `=`".into());
            }
            (Some(first), a + 2)
        } else {
            (None, a)
        };

        let dir_kw = ex.sym_text(t.aux[p]);
        if dir_kw == "const" {
            let val = arg_string(ex, call, p + 1, b)?;
            ops.push(ParsedOp {
                name,
                dir: Dir::Const,
                class: AsmRegClass::Reg,
                explicit_reg: None,
                reg: 0,
                const_val: Some(val),
                in_expr: None,
                out_expr: None,
                discard: false,
            });
            continue;
        }
        let dir = match dir_kw.as_str() {
            "in" => Dir::In,
            "out" | "lateout" => Dir::Out,
            "inout" | "inlateout" => Dir::InOut,
            "sym" => return Err(format!("unsupported asm! operand `{dir_kw}`")),
            other => return Err(format!("expected asm! operand direction, found `{other}`")),
        };

        if p + 1 >= b || t.kind[p + 1] != kind::OPEN_PAREN {
            return Err(format!("expected `(<reg>)` after asm! `{dir_kw}`"));
        }
        let close = group_end(&t.view(), p + 1, b);
        let (class, explicit_reg) = parse_reg_spec(ex, p + 2, close)?;
        let (elo, ehi) = strip_invis(ex, close + 1, b);
        if elo >= ehi {
            return Err(format!("missing expression for asm! `{dir_kw}` operand"));
        }

        let (in_expr, out_expr, discard) = match dir {
            Dir::In => (Some((elo, ehi)), None, false),
            Dir::Out => {
                if is_wildcard(ex, elo, ehi) {
                    (None, None, true)
                } else {
                    (None, Some((elo, ehi)), false)
                }
            }
            Dir::InOut => {
                if let Some(arrow) = find_fat_arrow(t, elo, ehi) {
                    let (ilo, ihi) = strip_invis(ex, elo, arrow);
                    let (olo, ohi) = strip_invis(ex, arrow + 2, ehi);
                    if ilo >= ihi || olo >= ohi {
                        return Err("invalid `inout` `in => out` operand".into());
                    }
                    if is_wildcard(ex, olo, ohi) {
                        (Some((ilo, ihi)), None, true)
                    } else {
                        (Some((ilo, ihi)), Some((olo, ohi)), false)
                    }
                } else {
                    (Some((elo, ehi)), Some((elo, ehi)), false)
                }
            }
            Dir::Const => unreachable!(),
        };

        ops.push(ParsedOp {
            name,
            dir,
            class,
            explicit_reg,
            reg: 0,
            const_val: None,
            in_expr,
            out_expr,
            discard,
        });
    }

    // Two-pass physical register allocation (`0..8` per class): reserve explicit registers first, then assign
    // distinct physical indices to every remaining register operand slot.
    let mut used_reg = 0u8;
    let mut used_vreg = 0u8;
    for op in &mut ops {
        if op.dir == Dir::Const {
            continue;
        }
        if let Some(r) = op.explicit_reg {
            let mask = match op.class {
                AsmRegClass::Reg => &mut used_reg,
                AsmRegClass::Vreg => &mut used_vreg,
            };
            *mask |= 1 << r;
            op.reg = r;
        }
    }
    for op in &mut ops {
        if op.dir == Dir::Const {
            continue;
        }
        if op.explicit_reg.is_none() {
            let mask = match op.class {
                AsmRegClass::Reg => &mut used_reg,
                AsmRegClass::Vreg => &mut used_vreg,
            };
            let free = (!*mask).trailing_zeros() as u8;
            if free >= 8 {
                return Err("too many asm! register operands (max 8 per class)".into());
            }
            *mask |= 1 << free;
            op.reg = free;
        }
    }

    let template = templates.join("\n");
    let formatted = if is_raw { template } else { substitute_template(&template, &ops)? };
    let stripped = strip_block_comments(&formatted);

    // Pure compiler barriers (comment-only like `asm!("/*{0}*/", inout(reg) p)` in `zmij` / `constant_time_eq`, or
    // `nop`-only like `core_arch`'s `asm!("nop", ...)`) with no separate output writes expand cleanly to 0 tokens.
    let is_identity_ops = ops.iter().all(|op| {
        matches!(op.dir, Dir::In | Dir::Const)
            || (op.dir == Dir::InOut && (op.discard || op.in_expr == op.out_expr))
    });
    if !noreturn && is_identity_ops && is_nop_only(&stripped) {
        return Ok(());
    }

    let insns = assemble_template(&stripped)?;

    let mut inputs = Vec::new();
    let mut in_exprs = Vec::new();
    let mut outputs = Vec::new();
    let mut out_exprs = Vec::new();
    for op in &ops {
        if let Some(expr) = op.in_expr {
            inputs.push(AsmIn { class: op.class, reg: op.reg });
            in_exprs.push(expr);
        }
        if matches!(op.dir, Dir::Out | Dir::InOut) {
            outputs.push(AsmOut { class: op.class, reg: op.reg, discard: op.discard });
            if let Some(expr) = op.out_expr {
                out_exprs.push(expr);
            }
        }
    }

    let asm_idx = ex.inline_asms.len();
    ex.inline_asms.push(InlineAsm { insns, inputs, outputs, noreturn });

    emit_asm_block(ex, call, asm_idx, &in_exprs, &out_exprs);
    Ok(())
}

fn strip_block_comments(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(start) = rest.find("/*") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        if let Some(end) = after.find("*/") {
            rest = &after[end + 2..];
        } else {
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out
}

fn iter_asm_lines(text: &str) -> impl Iterator<Item = &str> {
    text.lines().flat_map(|line| {
        let code = line.split_once("//").map_or(line, |(before, _)| before);
        code.split(';').map(str::trim).filter(|s| !s.is_empty())
    })
}

fn is_nop_only(template: &str) -> bool {
    iter_asm_lines(template).all(|line| line.eq_ignore_ascii_case("nop"))
}

fn substitute_template(template: &str, ops: &[ParsedOp]) -> Result<String, String> {
    let mut out = String::with_capacity(template.len() + 16);
    let bytes = template.as_bytes();
    let mut i = 0;
    let mut next_auto = 0usize;

    while i < bytes.len() {
        match bytes[i] {
            b'{' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'{' {
                    out.push('{');
                    i += 2;
                    continue;
                }
                let start = i + 1;
                let end = template[start..]
                    .find('}')
                    .map(|off| start + off)
                    .ok_or_else(|| "unclosed `{` in asm! template".to_string())?;
                let spec = &template[start..end];
                let (arg_ref, modifier) = match spec.split_once(':') {
                    Some((a, m)) => (a, Some(m)),
                    None => (spec, None),
                };
                let op = if arg_ref.is_empty() {
                    let cur = next_auto;
                    next_auto += 1;
                    ops.get(cur)
                        .ok_or_else(|| format!("asm! positional operand {cur} out of range"))?
                } else if arg_ref.bytes().all(|c| c.is_ascii_digit()) {
                    let cur: usize = arg_ref
                        .parse()
                        .map_err(|_| format!("invalid asm! operand index `{arg_ref}`"))?;
                    ops.get(cur)
                        .ok_or_else(|| format!("asm! operand index {cur} out of range"))?
                } else {
                    ops.iter()
                        .find(|o| o.name.as_deref() == Some(arg_ref))
                        .ok_or_else(|| format!("unknown asm! named operand `{arg_ref}`"))?
                };
                if let Some(val) = &op.const_val {
                    out.push_str(val);
                    i = end + 1;
                    continue;
                }
                let prefix = match (op.class, modifier) {
                    (AsmRegClass::Reg, None | Some("x")) => 'x',
                    (AsmRegClass::Reg, Some("w")) => 'w',
                    (AsmRegClass::Reg, Some(m)) => {
                        return Err(format!("invalid asm! register modifier `:{m}` for `reg`"));
                    }
                    (AsmRegClass::Vreg, None | Some("v")) => 'v',
                    (AsmRegClass::Vreg, Some("b")) => 'b',
                    (AsmRegClass::Vreg, Some("h")) => 'h',
                    (AsmRegClass::Vreg, Some("s")) => 's',
                    (AsmRegClass::Vreg, Some("d")) => 'd',
                    (AsmRegClass::Vreg, Some("q")) => 'q',
                    (AsmRegClass::Vreg, Some(m)) => {
                        return Err(format!("invalid asm! register modifier `:{m}` for `vreg`"));
                    }
                };
                out.push(prefix);
                out.push_str(&op.reg.to_string());
                i = end + 1;
            }
            b'}' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'}' {
                    out.push('}');
                    i += 2;
                } else {
                    return Err("unmatched `}` in asm! template".into());
                }
            }
            _ => {
                let ch = template[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
        }
    }
    Ok(out)
}

fn assemble_template(formatted: &str) -> Result<Vec<u32>, String> {
    let mut insns = Vec::new();
    for line in iter_asm_lines(formatted) {
        insns.push(assemble_line(line)?);
    }
    Ok(insns)
}

/// Assembles a single formatted AArch64 assembly instruction line into its exact 32-bit machine word.
pub fn assemble_line(line: &str) -> Result<u32, String> {
    let line = line.trim();
    if line.is_empty() {
        return Err("empty asm! instruction".into());
    }
    let (mnem_raw, rest) = match line.find(|c: char| c.is_ascii_whitespace()) {
        Some(pos) => (&line[..pos], line[pos..].trim()),
        None => (line, ""),
    };
    let mnem = mnem_raw.to_ascii_lowercase();
    let ops: Vec<&str> = if rest.is_empty() { vec![] } else { rest.split(',').map(str::trim).collect() };

    match mnem.as_str() {
        ".inst" | ".word" => {
            if ops.len() != 1 {
                return Err(format!("invalid AArch64 directive `{line}`"));
            }
            parse_imm_u32(ops[0]).ok_or_else(|| format!("invalid immediate in `{line}`"))
        }
        "nop" if ops.is_empty() => Ok(0xD503_201F),
        "yield" if ops.is_empty() => Ok(0xD503_203F),
        "wfe" if ops.is_empty() => Ok(0xD503_205F),
        "wfi" if ops.is_empty() => Ok(0xD503_207F),
        "sev" if ops.is_empty() => Ok(0xD503_209F),
        "sevl" if ops.is_empty() => Ok(0xD503_20BF),
        "sb" if ops.is_empty() => Ok(0xD503_30FF),
        "isb" => {
            if ops.is_empty() || (ops.len() == 1 && ops[0].eq_ignore_ascii_case("sy")) {
                Ok(0xD503_3FDF)
            } else {
                Err(format!("unsupported AArch64 `isb` option in `{line}`"))
            }
        }
        "dmb" | "dsb" => {
            if ops.len() != 1 {
                return Err(format!("expected barrier option in `{line}`"));
            }
            let crm: u32 = match ops[0].to_ascii_lowercase().as_str() {
                "oshld" => 0b0001,
                "oshst" => 0b0010,
                "osh" => 0b0011,
                "nshld" => 0b0101,
                "nshst" => 0b0110,
                "nsh" => 0b0111,
                "ishld" => 0b1001,
                "ishst" => 0b1010,
                "ish" => 0b1011,
                "ld" => 0b1101,
                "st" => 0b1110,
                "sy" => 0b1111,
                _ => return Err(format!("unsupported AArch64 barrier option `{}` in `{line}`", ops[0])),
            };
            let base = if mnem == "dmb" { 0xD503_30BF } else { 0xD503_309F };
            Ok(base | (crm << 8))
        }
        "brk" => {
            if ops.len() != 1 {
                return Err(format!("expected immediate in `{line}`"));
            }
            let imm = parse_imm_u32(ops[0]).ok_or_else(|| format!("invalid immediate in `{line}`"))?;
            if imm > 0xFFFF {
                return Err(format!("brk immediate out of range in `{line}`"));
            }
            Ok(0xD420_0000 | (imm << 5))
        }
        "fcvt" => {
            if ops.len() != 2 {
                return Err(format!("expected 2 operands in `{line}`"));
            }
            let (dp, rd) = parse_fp_reg(ops[0]).ok_or_else(|| format!("invalid fp reg `{}` in `{line}`", ops[0]))?;
            let (sp, rn) = parse_fp_reg(ops[1]).ok_or_else(|| format!("invalid fp reg `{}` in `{line}`", ops[1]))?;
            if dp == sp {
                return Err(format!("fcvt source and destination precisions must differ in `{line}`"));
            }
            Ok(0x1E22_4000 | (fp_type(sp) << 22) | (fp_type(dp) << 15) | (rn << 5) | rd)
        }
        "fmul" | "fdiv" | "fadd" | "fsub" => {
            if ops.len() != 3 {
                return Err(format!("expected 3 operands in `{line}`"));
            }
            let (dp, rd) = parse_fp_reg(ops[0]).ok_or_else(|| format!("invalid fp reg `{}` in `{line}`", ops[0]))?;
            let (np, rn) = parse_fp_reg(ops[1]).ok_or_else(|| format!("invalid fp reg `{}` in `{line}`", ops[1]))?;
            let (mp, rm) = parse_fp_reg(ops[2]).ok_or_else(|| format!("invalid fp reg `{}` in `{line}`", ops[2]))?;
            if dp != np || dp != mp {
                return Err(format!("mismatched fp register precisions in `{line}`"));
            }
            let base = match mnem.as_str() {
                "fmul" => 0x1E20_0800,
                "fdiv" => 0x1E20_1800,
                "fadd" => 0x1E20_2800,
                _ => 0x1E20_3800,
            };
            Ok(base | (fp_type(dp) << 22) | (rm << 16) | (rn << 5) | rd)
        }
        "fmadd" | "fmsub" | "fnmadd" | "fnmsub" => {
            if ops.len() != 4 {
                return Err(format!("expected 4 operands in `{line}`"));
            }
            let (dp, rd) = parse_fp_reg(ops[0]).ok_or_else(|| format!("invalid fp reg `{}` in `{line}`", ops[0]))?;
            let (np, rn) = parse_fp_reg(ops[1]).ok_or_else(|| format!("invalid fp reg `{}` in `{line}`", ops[1]))?;
            let (mp, rm) = parse_fp_reg(ops[2]).ok_or_else(|| format!("invalid fp reg `{}` in `{line}`", ops[2]))?;
            let (ap, ra) = parse_fp_reg(ops[3]).ok_or_else(|| format!("invalid fp reg `{}` in `{line}`", ops[3]))?;
            if dp != np || dp != mp || dp != ap {
                return Err(format!("mismatched fp register precisions in `{line}`"));
            }
            let base = match mnem.as_str() {
                "fmadd" => 0x1F00_0000,
                "fmsub" => 0x1F00_8000,
                "fnmadd" => 0x1F20_0000,
                _ => 0x1F20_8000,
            };
            Ok(base | (fp_type(dp) << 22) | (rm << 16) | (ra << 10) | (rn << 5) | rd)
        }
        "fsqrt" | "frintn" | "frintp" | "frintm" | "frintz" | "frinta" | "frintx" | "frinti" => {
            if ops.len() != 2 {
                return Err(format!("expected 2 operands in `{line}`"));
            }
            let (dp, rd) = parse_fp_reg(ops[0]).ok_or_else(|| format!("invalid fp reg `{}` in `{line}`", ops[0]))?;
            let (np, rn) = parse_fp_reg(ops[1]).ok_or_else(|| format!("invalid fp reg `{}` in `{line}`", ops[1]))?;
            if dp != np {
                return Err(format!("mismatched fp register precisions in `{line}`"));
            }
            let base = match mnem.as_str() {
                "fsqrt" => 0x1E21_C000,
                "frintn" => 0x1E24_4000,
                "frintp" => 0x1E24_C000,
                "frintm" => 0x1E25_4000,
                "frintz" => 0x1E25_C000,
                "frinta" => 0x1E26_4000,
                "frintx" => 0x1E27_4000,
                _ => 0x1E27_C000,
            };
            Ok(base | (fp_type(dp) << 22) | (rn << 5) | rd)
        }
        "fcvtl" | "fcvtl2" | "fcvtn" | "fcvtn2" => {
            if ops.len() != 2 {
                return Err(format!("expected 2 operands in `{line}`"));
            }
            let (rd, da) = parse_vec_reg(ops[0]).ok_or_else(|| format!("invalid vector reg `{}` in `{line}`", ops[0]))?;
            let (rn, na) = parse_vec_reg(ops[1]).ok_or_else(|| format!("invalid vector reg `{}` in `{line}`", ops[1]))?;
            let base: u32 = match (mnem.as_str(), da, na) {
                ("fcvtl", "4s", "4h") => 0x0E21_7800,
                ("fcvtl", "2d", "2s") => 0x0E61_7800,
                ("fcvtl2", "4s", "8h") => 0x4E21_7800,
                ("fcvtl2", "2d", "4s") => 0x4E61_7800,
                ("fcvtn", "4h", "4s") => 0x0E21_6800,
                ("fcvtn", "2s", "2d") => 0x0E61_6800,
                ("fcvtn2", "8h", "4s") => 0x4E21_6800,
                ("fcvtn2", "4s", "2d") => 0x4E61_6800,
                _ => return Err(format!("unsupported vector arrangement in `{line}`")),
            };
            Ok(base | (rn << 5) | rd)
        }
        "cmeq" | "and" => {
            if ops.len() != 3 {
                return Err(format!("expected 3 operands in `{line}`"));
            }
            let (rd, da) = parse_vec_reg(ops[0]).ok_or_else(|| format!("invalid vector reg `{}` in `{line}`", ops[0]))?;
            let (rn, na) = parse_vec_reg(ops[1]).ok_or_else(|| format!("invalid vector reg `{}` in `{line}`", ops[1]))?;
            let (rm, ma) = parse_vec_reg(ops[2]).ok_or_else(|| format!("invalid vector reg `{}` in `{line}`", ops[2]))?;
            if da != na || da != ma {
                return Err(format!("mismatched vector arrangements in `{line}`"));
            }
            let base: u32 = match (mnem.as_str(), da) {
                ("cmeq", "16b") => 0x6E20_8C00,
                ("cmeq", "8b") => 0x2E20_8C00,
                ("and", "16b") => 0x4E20_1C00,
                ("and", "8b") => 0x0E20_1C00,
                _ => return Err(format!("unsupported vector arrangement in `{line}`")),
            };
            Ok(base | (rm << 16) | (rn << 5) | rd)
        }
        "shrn" => {
            if ops.len() != 3 {
                return Err(format!("expected 3 operands in `{line}`"));
            }
            let (rd, da) = parse_vec_reg(ops[0]).ok_or_else(|| format!("invalid vector reg `{}` in `{line}`", ops[0]))?;
            let (rn, na) = parse_vec_reg(ops[1]).ok_or_else(|| format!("invalid vector reg `{}` in `{line}`", ops[1]))?;
            let shift = parse_imm_u32(ops[2]).ok_or_else(|| format!("invalid shift immediate in `{line}`"))?;
            let esize: u32 = match (da, na) {
                ("8b", "8h") => 8,
                ("4h", "4s") => 16,
                ("2s", "2d") => 32,
                _ => return Err(format!("unsupported shrn vector arrangement in `{line}`")),
            };
            if shift == 0 || shift > esize {
                return Err(format!("shrn shift out of range in `{line}`"));
            }
            let imm = (esize << 1) - shift;
            Ok(0x0F00_8400 | (imm << 16) | (rn << 5) | rd)
        }
        "mov" => {
            if ops.len() != 2 {
                return Err(format!("expected 2 operands in `{line}`"));
            }
            let (is64_d, rd) = parse_gp_reg(ops[0]).ok_or_else(|| format!("invalid gp reg `{}` in `{line}`", ops[0]))?;
            let (is64_m, rm) = parse_gp_reg(ops[1]).ok_or_else(|| format!("invalid gp reg `{}` in `{line}`", ops[1]))?;
            if is64_d != is64_m {
                return Err(format!("mismatched register widths in `{line}`"));
            }
            let base = if is64_d { 0xAA00_03E0 } else { 0x2A00_03E0 };
            Ok(base | (rm << 16) | rd)
        }
        "fmov" => {
            if ops.len() != 2 {
                return Err(format!("expected 2 operands in `{line}`"));
            }
            if let (Some((dp, rd)), Some((sp, rn))) = (parse_fp_reg(ops[0]), parse_fp_reg(ops[1])) {
                if dp != sp {
                    return Err(format!("mismatched fp widths in `{line}`"));
                }
                return Ok(0x1E20_4000 | (fp_type(dp) << 22) | (rn << 5) | rd);
            }
            if let (Some((dp, rd)), Some((is64, rn))) = (parse_fp_reg(ops[0]), parse_gp_reg(ops[1])) {
                let base = match (dp, is64) {
                    ('s', false) => 0x1E27_0000,
                    ('d', true) => 0x9E67_0000,
                    ('h', false) => 0x1EE7_0000,
                    _ => return Err(format!("unsupported fmov register pair in `{line}`")),
                };
                return Ok(base | (rn << 5) | rd);
            }
            if let (Some((is64, rd)), Some((sp, rn))) = (parse_gp_reg(ops[0]), parse_fp_reg(ops[1])) {
                let base = match (sp, is64) {
                    ('s', false) => 0x1E26_0000,
                    ('d', true) => 0x9E66_0000,
                    ('h', false) => 0x1EE6_0000,
                    _ => return Err(format!("unsupported fmov register pair in `{line}`")),
                };
                return Ok(base | (rn << 5) | rd);
            }
            Err(format!("unsupported fmov operands in `{line}`"))
        }
        "add" | "sub" => {
            if ops.len() != 3 {
                return Err(format!("expected 3 operands in `{line}`"));
            }
            let (is64_d, rd) = parse_gp_reg(ops[0]).ok_or_else(|| format!("invalid gp reg `{}` in `{line}`", ops[0]))?;
            let (is64_n, rn) = parse_gp_reg(ops[1]).ok_or_else(|| format!("invalid gp reg `{}` in `{line}`", ops[1]))?;
            if is64_d != is64_n {
                return Err(format!("mismatched register widths in `{line}`"));
            }
            if let Some((is64_m, rm)) = parse_gp_reg(ops[2]) {
                if is64_m != is64_d {
                    return Err(format!("mismatched register widths in `{line}`"));
                }
                let base = match (mnem.as_str(), is64_d) {
                    ("add", true) => 0x8B00_0000,
                    ("add", false) => 0x0B00_0000,
                    ("sub", true) => 0xCB00_0000,
                    _ => 0x4B00_0000,
                };
                return Ok(base | (rm << 16) | (rn << 5) | rd);
            }
            if let Some(imm) = parse_imm_u32(ops[2]) {
                if imm >= (1 << 12) {
                    return Err(format!("immediate out of 12-bit range in `{line}`"));
                }
                let base = match (mnem.as_str(), is64_d) {
                    ("add", true) => 0x9100_0000,
                    ("add", false) => 0x1100_0000,
                    ("sub", true) => 0xD100_0000,
                    _ => 0x5100_0000,
                };
                return Ok(base | (imm << 10) | (rn << 5) | rd);
            }
            Err(format!("invalid third operand `{}` in `{line}`", ops[2]))
        }
        "mul" => {
            if ops.len() != 3 {
                return Err(format!("expected 3 operands in `{line}`"));
            }
            let (is64_d, rd) = parse_gp_reg(ops[0]).ok_or_else(|| format!("invalid gp reg `{}` in `{line}`", ops[0]))?;
            let (is64_n, rn) = parse_gp_reg(ops[1]).ok_or_else(|| format!("invalid gp reg `{}` in `{line}`", ops[1]))?;
            let (is64_m, rm) = parse_gp_reg(ops[2]).ok_or_else(|| format!("invalid gp reg `{}` in `{line}`", ops[2]))?;
            if is64_d != is64_n || is64_d != is64_m {
                return Err(format!("mismatched register widths in `{line}`"));
            }
            let base = if is64_d { 0x9B00_7C00 } else { 0x1B00_7C00 };
            Ok(base | (rm << 16) | (rn << 5) | rd)
        }
        "mrs" => {
            if ops.len() != 2 {
                return Err(format!("expected 2 operands in `{line}`"));
            }
            let (is64, rd) = parse_gp_reg(ops[0]).ok_or_else(|| format!("invalid gp reg `{}` in `{line}`", ops[0]))?;
            if !is64 {
                return Err(format!("mrs destination must be 64-bit x-register in `{line}`"));
            }
            let base = match ops[1].to_ascii_lowercase().as_str() {
                "cntvct_el0" => 0xD53B_E040,
                "cntfrq_el0" => 0xD53B_E000,
                "tpidr_el0" => 0xD53B_D040,
                "tpidrro_el0" => 0xD53B_D060,
                "fpcr" => 0xD53B_4400,
                "fpsr" => 0xD53B_4420,
                "dit" => 0xD53B_42A0,
                other => return Err(format!("unsupported AArch64 sysreg `{other}` in `{line}`")),
            };
            Ok(base | rd)
        }
        "msr" => {
            if ops.len() != 2 {
                return Err(format!("expected 2 operands in `{line}`"));
            }
            let sysreg = ops[0].to_ascii_lowercase();
            if sysreg == "dit"
                && let Some(imm) = parse_imm_u32(ops[1])
            {
                if imm > 15 {
                    return Err(format!("msr dit immediate out of range in `{line}`"));
                }
                return Ok(0xD503_405F | (imm << 8));
            }
            let (is64, rn) = parse_gp_reg(ops[1]).ok_or_else(|| format!("invalid gp reg `{}` in `{line}`", ops[1]))?;
            if !is64 {
                return Err(format!("msr source must be 64-bit x-register in `{line}`"));
            }
            let base = match sysreg.as_str() {
                "fpcr" => 0xD51B_4400,
                "fpsr" => 0xD51B_4420,
                "dit" => 0xD51B_42A0,
                other => return Err(format!("unsupported AArch64 sysreg `{other}` in `{line}`")),
            };
            Ok(base | rn)
        }
        _ => Err(format!("unsupported AArch64 inline asm instruction `{line}`")),
    }
}

fn fp_type(prec: char) -> u32 {
    match prec {
        's' => 0b00,
        'd' => 0b01,
        'h' => 0b11,
        _ => unreachable!(),
    }
}

fn parse_gp_reg(s: &str) -> Option<(bool, u32)> {
    let s = s.trim();
    if s.eq_ignore_ascii_case("xzr") {
        return Some((true, 31));
    }
    if s.eq_ignore_ascii_case("wzr") {
        return Some((false, 31));
    }
    if s.eq_ignore_ascii_case("fp") {
        return Some((true, 29));
    }
    if s.eq_ignore_ascii_case("lr") {
        return Some((true, 30));
    }
    let b = s.as_bytes();
    if b.len() < 2 {
        return None;
    }
    let is64 = match b[0].to_ascii_lowercase() {
        b'x' => true,
        b'w' => false,
        _ => return None,
    };
    let n: u32 = s[1..].parse().ok()?;
    (n < 31).then_some((is64, n))
}

fn parse_fp_reg(s: &str) -> Option<(char, u32)> {
    let s = s.trim();
    let b = s.as_bytes();
    if b.len() < 2 {
        return None;
    }
    let p = b[0].to_ascii_lowercase() as char;
    if !matches!(p, 'h' | 's' | 'd') {
        return None;
    }
    let n: u32 = s[1..].parse().ok()?;
    (n < 32).then_some((p, n))
}

fn parse_vec_reg(s: &str) -> Option<(u32, &'static str)> {
    let (reg, arr) = s.trim().split_once('.')?;
    let b = reg.as_bytes();
    if b.len() < 2 || b[0].to_ascii_lowercase() != b'v' {
        return None;
    }
    let n: u32 = reg[1..].parse().ok()?;
    if n >= 32 {
        return None;
    }
    let arr = match arr.to_ascii_lowercase().as_str() {
        "8b" => "8b",
        "16b" => "16b",
        "4h" => "4h",
        "8h" => "8h",
        "2s" => "2s",
        "4s" => "4s",
        "2d" => "2d",
        _ => return None,
    };
    Some((n, arr))
}

fn parse_imm_u32(s: &str) -> Option<u32> {
    let s = s.trim().strip_prefix('#').unwrap_or(s.trim()).trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).ok()
    } else if let Some(bin) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
        u32::from_str_radix(bin, 2).ok()
    } else if let Some(oct) = s.strip_prefix("0o").or_else(|| s.strip_prefix("0O")) {
        u32::from_str_radix(oct, 8).ok()
    } else {
        s.parse::<u32>().ok()
    }
}

/// Emits the marker block directly into `ex.toks` without allocating new hygiene contexts:
/// ```ignore
/// {
///     let __concorde_asm_id: usize = <asm_idx>;
///     let _ = (&(<in_0>), &(<in_1>),); // or `let _ = ();`
///     <out_0> = unsafe { ::core::mem::MaybeUninit::uninit().assume_init() };
/// }
/// ```
fn emit_asm_block(
    ex: &mut Expander,
    call: &Call,
    asm_idx: usize,
    in_exprs: &[(usize, usize)],
    out_exprs: &[(usize, usize)],
) {
    let t = call.path_tok as usize;
    let span = (ex.toks.lo[t], ex.toks.hi[t]);
    let ctx = ex.toks.ctx[t];

    let ident = |ex: &mut Expander, name: &str| {
        let s = ex.syms.intern(&mut ex.src, name.as_bytes());
        ex.toks.push(kind::IDENT, 0, span.0, span.1, s, ctx);
    };
    let punct = |ex: &mut Expander, c: char, joint: bool| {
        ex.toks.push(kind::PUNCT, if joint { F_JOINT } else { 0 }, span.0, span.1, c as u32, 0);
    };
    let colons = |ex: &mut Expander| {
        punct(ex, ':', true);
        punct(ex, ':', false);
    };
    let open = |ex: &mut Expander, c: char| {
        let k = match c {
            '(' => kind::OPEN_PAREN,
            '[' => kind::OPEN_BRACKET,
            _ => kind::OPEN_BRACE,
        };
        ex.toks.push(k, 0, span.0, span.1, c as u32, 0);
    };
    let close = |ex: &mut Expander, c: char| {
        let k = match c {
            ')' => kind::CLOSE_PAREN,
            ']' => kind::CLOSE_BRACKET,
            _ => kind::CLOSE_BRACE,
        };
        ex.toks.push(k, 0, span.0, span.1, c as u32, 0);
    };

    open(ex, '{');

    // `let __concorde_asm_id: usize = <asm_idx>;`
    ident(ex, "let");
    ident(ex, "__concorde_asm_id");
    punct(ex, ':', false);
    ident(ex, "usize");
    punct(ex, '=', false);
    let (ilo, ihi) = ex.src.add(asm_idx.to_string().as_bytes());
    ex.toks.push(kind::LIT_INT, 0, ilo, ihi, NO_SYM, 0);
    punct(ex, ';', false);

    // `let _ = (&(<in_0>), ...);` or `let _ = ();`
    ident(ex, "let");
    ident(ex, "_");
    punct(ex, '=', false);
    open(ex, '(');
    for &(a, b) in in_exprs {
        punct(ex, '&', false);
        open(ex, '(');
        ex.toks.copy_range(a, b);
        close(ex, ')');
        punct(ex, ',', false);
    }
    close(ex, ')');
    punct(ex, ';', false);

    // `<out_j> = unsafe { ::core::mem::MaybeUninit::uninit().assume_init() };`
    for &(a, b) in out_exprs {
        ex.toks.copy_range(a, b);
        punct(ex, '=', false);
        ident(ex, "unsafe");
        open(ex, '{');
        colons(ex);
        ident(ex, "core");
        colons(ex);
        ident(ex, "mem");
        colons(ex);
        ident(ex, "MaybeUninit");
        colons(ex);
        ident(ex, "uninit");
        open(ex, '(');
        close(ex, ')');
        punct(ex, '.', false);
        ident(ex, "assume_init");
        open(ex, '(');
        close(ex, ')');
        close(ex, '}');
        punct(ex, ';', false);
    }

    close(ex, '}');
}
