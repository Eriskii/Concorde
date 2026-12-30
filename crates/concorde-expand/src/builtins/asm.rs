//! Real AArch64 inline `asm!` expansion (`BI_ASM`) and x86_64 markerless barrier expansion.
//!
//! Parses Rust `asm!(templates..., operands..., options(...))`, allocates physical ARM64 registers `0..8` per class
//! (`Reg` = `x0..x7`/`w0..w7`, `Vreg` = `v0..v7`/`h`/`s`/`d`/`q`), substitutes `{...}` placeholders, assembles each
//! instruction line into its exact 32-bit AArch64 machine word, records the [`InlineAsm`] in `Expander::inline_asms`,
//! and emits the marker block `{ let __concorde_asm_id: usize = idx; let _ = (...); out = ...; }` that
//! `concorde-lower` lowers to real inline-asm MIR.

use super::lit::arg_string;
use super::*;
use crate::arena::k;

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
    /// `0..8` ABI slot passed to `concorde-lower` (`AsmIn::reg` / `AsmOut::reg`).
    reg: u8,
    /// Actual physical register used in the assembled instructions (differs from `reg` for bridged `x8..=x11`).
    asm_reg: u8,
    const_val: Option<String>,
    in_expr: Option<(usize, usize)>,
    out_expr: Option<(usize, usize)>,
    discard: bool,
}

pub(crate) fn is_template_arg(ex: &Expander, lo: usize, hi: usize) -> bool {
    let (lo, hi) = ex.strip_invis_parens(lo, hi);
    if lo >= hi {
        return false;
    }
    let t = &ex.toks;
    if hi == lo + 1 && matches!(t.kind[lo], kind::LIT_STR | kind::LIT_RAW_STR) {
        return true;
    }
    let mut i = lo;
    let is_colon2 = |k: usize| {
        k + 1 < hi && t.kind[k] == kind::PUNCT && t.aux[k] == b':' as u32 && t.aux[k + 1] == b':' as u32
    };
    if is_colon2(i) {
        i += 2;
    }
    while i < hi && t.kind[i] == kind::IDENT {
        i += 1;
        if is_colon2(i) {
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

/// Whether any leading template argument of an `asm!(...)` call is a macro call (`div!()`, etc.) whose macro is
/// not yet in scope (e.g. `num-bigint`'s `cfg_digit!(macro_rules! div { ... }); asm!(div!(), ...)`), so `calls.rs`
/// can defer the `asm!` call to the next body round after the sibling macro defines it.
pub(crate) fn has_unresolved_template_macro(
    ex: &Expander,
    call: &Call,
    memo: &mut crate::driver::scope::ResolveCtxMemo<'_>,
) -> bool {
    let parts = split_commas(&ex.toks, call.args.0, call.args.1);
    for &(a, b) in &parts {
        if !is_template_arg(ex, a, b) {
            break;
        }
        let (lo, hi) = ex.strip_invis_parens(a, b);
        if hi == lo + 1 && matches!(ex.toks.kind[lo], kind::LIT_STR | kind::LIT_RAW_STR) {
            continue;
        }
        if let Some((segs, global, _)) = super::lit::call_path(ex, lo, hi)
            && ex.resolve_path_memo(call.node, &segs, global, memo).is_none()
        {
            return true;
        }
    }
    false
}

fn is_eq_punct(t: &Toks, i: usize, hi: usize) -> bool {
    i < hi
        && t.kind[i] == kind::PUNCT
        && t.aux[i] == b'=' as u32
        && !(i + 1 < hi && t.kind[i + 1] == kind::PUNCT && matches!(t.aux[i + 1] as u8, b'>' | b'='))
}

fn find_fat_arrow(t: &Toks, lo: usize, hi: usize) -> Option<usize> {
    let mut depth = 0usize;
    for i in lo..hi {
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
    }
    None
}

fn parse_explicit_reg(s: &str) -> Result<(AsmRegClass, u8), String> {
    let err = || format!("unsupported asm! explicit register `\"{s}\"`");
    if s.eq_ignore_ascii_case("lr") {
        return Ok((AsmRegClass::Reg, 30));
    }
    let b = s.as_bytes();
    if b.len() < 2 {
        return Err(err());
    }
    let class = match b[0].to_ascii_lowercase() {
        b'x' | b'w' => AsmRegClass::Reg,
        b'v' | b'b' | b'h' | b's' | b'd' | b'q' => AsmRegClass::Vreg,
        _ => return Err(err()),
    };
    let n: u8 = s[1..].parse().map_err(|_| err())?;
    let max_arch = match class {
        AsmRegClass::Reg => 31, // `x0..=x30` / `w0..=w30`
        AsmRegClass::Vreg => 32, // `v0..=v31`
    };
    if n >= max_arch {
        return Err(err());
    }
    Ok((class, n))
}

fn parse_reg_spec(ex: &Expander, lo: usize, hi: usize) -> Result<(AsmRegClass, Option<u8>), String> {
    let (lo, hi) = ex.strip_invis_parens(lo, hi);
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
    let (lo, hi) = ex.strip_invis_parens(lo, hi);
    hi == lo + 1 && ex.toks.kind[lo] == kind::IDENT && ex.sym_text(ex.toks.aux[lo]) == "_"
}

/// Parses an operand expression after `(<reg>)` into `(in_expr, out_expr, discard, inout_same)`.
fn parse_dir_expr(
    ex: &Expander,
    dir: Dir,
    elo: usize,
    ehi: usize,
) -> Result<(Option<(usize, usize)>, Option<(usize, usize)>, bool, bool), String> {
    match dir {
        Dir::In => Ok((Some((elo, ehi)), None, false, false)),
        Dir::Out => Ok(if is_wildcard(ex, elo, ehi) { (None, None, true, false) } else { (None, Some((elo, ehi)), false, false) }),
        Dir::InOut => {
            if let Some(arrow) = find_fat_arrow(&ex.toks, elo, ehi) {
                let (ilo, ihi) = ex.strip_invis_parens(elo, arrow);
                let (olo, ohi) = ex.strip_invis_parens(arrow + 2, ehi);
                if ilo >= ihi || olo >= ohi {
                    return Err("invalid `inout` `in => out` operand".into());
                }
                Ok(if is_wildcard(ex, olo, ohi) {
                    (Some((ilo, ihi)), None, true, false)
                } else {
                    (Some((ilo, ihi)), Some((olo, ohi)), false, false)
                })
            } else {
                Ok((Some((elo, ehi)), Some((elo, ehi)), false, true))
            }
        }
        Dir::Const => unreachable!(),
    }
}

/// Expands `asm!(...)` (`BI_ASM`): on `x86_64`, emits a markerless well-typed block (0 ARM64 `InlineAsm` records);
/// on `aarch64`, parses templates and operands, assembles AArch64 instructions, records [`InlineAsm`] in
/// `ex.inline_asms`, and emits the marker block directly into `ex.toks` (0 hygiene contexts).
pub fn expand(ex: &mut Expander, _m: u32, call: &Call) -> Result<(), String> {
    let cr = if call.node == NONE { 0 } else { ex.crate_of(call.node) as usize };
    let is_x86_64 = ex.crates[cr].cfg.has("target_arch=x86_64")
        || (ex.opts.target_x86_64 && !ex.crates[cr].cfg.has("target_arch=aarch64"));

    let parts = split_commas(&ex.toks, call.args.0, call.args.1);
    let mut templates = Vec::new();
    let mut all_templates_known = true;
    let mut idx = 0;
    while idx < parts.len() && is_template_arg(ex, parts[idx].0, parts[idx].1) {
        match arg_string(ex, call, parts[idx].0, parts[idx].1) {
            Ok(s) => templates.push(s),
            Err(e) if !is_x86_64 || e.starts_with(super::EAGER) => return Err(e),
            Err(_) => all_templates_known = false,
        }
        idx += 1;
    }
    if idx == 0 {
        return Err("asm! requires at least a template string".into());
    }

    let mut ops: Vec<ParsedOp> = Vec::new();
    let mut inout_same: Vec<(usize, usize)> = Vec::new();
    let mut x86_regs: Vec<Option<String>> = Vec::new();
    let mut x86_same_out: Vec<Option<(usize, usize)>> = Vec::new();
    let mut noreturn = false;
    let mut is_raw = false;
    let mut att_syntax = false;

    for &(a, b) in &parts[idx..] {
        let (a, b) = ex.strip_invis_parens(a, b);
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
                let (oa, ob) = ex.strip_invis_parens(oa, ob);
                if oa >= ob {
                    continue;
                }
                if !is_x86_64 && (ob != oa + 1 || t.kind[oa] != kind::IDENT) {
                    return Err("invalid asm! option".into());
                }
                if ob == oa + 1 && t.kind[oa] == kind::IDENT {
                    match ex.sym_text(t.aux[oa]).as_str() {
                        "noreturn" => noreturn = true,
                        "raw" => is_raw = true,
                        "att_syntax" => att_syntax = true,
                        "pure" | "nomem" | "readonly" | "preserves_flags" | "nostack" | "may_unwind" => {}
                        other if !is_x86_64 => return Err(format!("unknown asm! option `{other}`")),
                        _ => {}
                    }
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
            if !is_x86_64 {
                let val = eval_asm_const(ex, call, cr, p + 1, b)?;
                ops.push(ParsedOp {
                    name, dir: Dir::Const, class: AsmRegClass::Reg, explicit_reg: None,
                    reg: 0, asm_reg: 0, const_val: Some(val), in_expr: None, out_expr: None, discard: false,
                });
            }
            continue;
        }
        if is_x86_64 && matches!(dir_kw.as_str(), "sym" | "label") {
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
        let (class, explicit_reg) = if is_x86_64 { (AsmRegClass::Reg, None) } else { parse_reg_spec(ex, p + 2, close)? };
        if is_x86_64 {
            let (rlo, rhi) = ex.strip_invis_parens(p + 2, close);
            let reg_spec = if rhi == rlo + 1 {
                match t.kind[rlo] {
                    kind::LIT_STR | kind::LIT_RAW_STR => {
                        let raw = ex.src.text(t.lo[rlo], t.hi[rlo]);
                        unquote(raw, t.kind[rlo])
                    }
                    kind::IDENT => Some(ex.sym_text(t.aux[rlo])),
                    _ => None,
                }
            } else {
                None
            };
            x86_regs.push(reg_spec);
        }
        let (elo, ehi) = ex.strip_invis_parens(close + 1, b);
        if elo >= ehi {
            return Err(format!("missing expression for asm! `{dir_kw}` operand"));
        }
        let (in_expr, out_expr, discard, same) = parse_dir_expr(ex, dir, elo, ehi)?;
        if is_x86_64 {
            if same {
                inout_same.push((elo, ehi));
            }
            x86_same_out.push(if same { Some((elo, ehi)) } else { out_expr });
        }
        ops.push(ParsedOp {
            name, dir, class, explicit_reg, reg: 0, asm_reg: 0, const_val: None, in_expr,
            out_expr: if is_x86_64 && same { None } else { out_expr }, discard,
        });
    }

    if is_x86_64 {
        let stripped = strip_block_comments(&templates.join("\n"));
        if all_templates_known
            && !noreturn
            && (try_emit_x86_div(ex, call, &stripped, &ops, &x86_regs, &x86_same_out)
                || try_emit_x86_sse_math(ex, call, &stripped, &ops, &x86_regs, &x86_same_out, att_syntax))
        {
            return Ok(());
        }
        let in_exprs: Vec<_> = ops.iter().filter_map(|o| o.in_expr).collect();
        let mut out_exprs: Vec<_> = ops.iter().filter_map(|o| o.out_expr).collect();
        if !(all_templates_known && is_x86_barrier_only(&stripped)) {
            out_exprs.extend(inout_same);
        }
        // Always emit a valid block expression (`{}` when empty) so `asm!` works in `ENTRY_EXPR` position
        // (e.g., `unsafe { core::arch::asm!("nop") };`).
        emit_asm_block(ex, call, None, &in_exprs, &out_exprs, noreturn);
        return Ok(());
    }

    // Physical register allocation:
    // 1. Reserve explicit physical registers (`x0..x15` / `v0..v7`).
    // 2. When a block has > 8 GP operands, allocate live inputs/outputs into ABI slots `0..8` first and place
    //    discard-only scratch `out(reg) _` into caller-saved `x8..x15` (`OP_INSN` may freely clobber `x0..x15`, and
    //    `inline_asm.rs` skips `discard` outputs). Otherwise preserve operand-order `0..8` allocation.
    let spill_gp_scratch = ops.iter().filter(|o| o.dir != Dir::Const && o.class == AsmRegClass::Reg).count() > 8;
    let is_spilled_scratch = |o: &ParsedOp| {
        spill_gp_scratch
            && o.class == AsmRegClass::Reg
            && o.dir == Dir::Out
            && o.discard
            && o.in_expr.is_none()
            && o.explicit_reg.is_none()
    };
    let (mut used_reg, mut used_vreg) = (0u32, 0u8);
    for op in ops.iter_mut().filter(|o| o.dir != Dir::Const) {
        if let Some(r) = op.explicit_reg {
            match op.class {
                AsmRegClass::Reg => {
                    used_reg |= 1u32 << r;
                    if r < 8 {
                        (op.reg, op.asm_reg) = (r, r);
                    }
                }
                AsmRegClass::Vreg if r < 8 => {
                    used_vreg |= 1u8 << r;
                    (op.reg, op.asm_reg) = (r, r);
                }
                _ => {}
            }
        }
    }
    for op in ops.iter_mut().filter(|o| o.dir != Dir::Const && o.explicit_reg.is_none_or(|r| r >= 8) && !is_spilled_scratch(o)) {
        let free = match op.class {
            AsmRegClass::Reg => {
                let f = (!(used_reg as u8)).trailing_zeros() as u8;
                if f >= 8 {
                    return Err("too many asm! live register operands (max 8 per class)".into());
                }
                used_reg |= 1u32 << f;
                f
            }
            AsmRegClass::Vreg => {
                let f = (!used_vreg).trailing_zeros() as u8;
                if f >= 8 {
                    return Err("too many asm! register operands (max 8 per class)".into());
                }
                used_vreg |= 1u8 << f;
                f
            }
        };
        op.reg = free;
        op.asm_reg = op.explicit_reg.unwrap_or(free);
    }
    if spill_gp_scratch {
        for op in ops.iter_mut().filter(|o| is_spilled_scratch(o)) {
            let hi = (!((used_reg >> 8) as u8)).trailing_zeros() as u8;
            let free = if hi < 8 { 8 + hi } else { (!(used_reg as u8)).trailing_zeros() as u8 };
            if free >= 16 {
                return Err("too many asm! register operands (max 16 GP registers)".into());
            }
            used_reg |= 1u32 << free;
            (op.reg, op.asm_reg) = (free, free);
        }
    }

    let template = templates.join("\n");
    let formatted = if is_raw { template } else { substitute_template(&template, &ops)? };
    let stripped = strip_block_comments(&formatted);
    let is_identity_ops = ops.iter().all(|op| {
        matches!(op.dir, Dir::In | Dir::Const)
            || (op.dir == Dir::InOut && (op.discard || op.in_expr == op.out_expr))
    });
    if !noreturn && is_identity_ops && is_nop_only(&stripped) {
        // Emit a valid `{}` / input-evaluating block expression (never 0 tokens!) so expression-position
        // `unsafe { core::arch::asm!("nop", options(nomem, preserves_flags, nostack)) };` parses as `()`.
        let in_exprs: Vec<_> = ops.iter().filter_map(|o| o.in_expr).collect();
        emit_asm_block(ex, call, None, &in_exprs, &[], false);
        return Ok(());
    }
    for op in &ops {
        if let Some(r) = op.explicit_reg {
            let limit = match op.class {
                AsmRegClass::Reg => 16, // `x0..x7` direct + `x8..x15` caller-saved bridged
                AsmRegClass::Vreg => 8,
            };
            if r >= limit {
                let prefix = if op.class == AsmRegClass::Reg { 'x' } else { 'v' };
                return Err(format!(
                    "unsupported asm! explicit register `\"{prefix}{r}\"` (only registers 0..{limit} supported)"
                ));
            }
        }
    }

    let mut insns = Vec::new();
    for op in ops.iter().filter(|o| o.class == AsmRegClass::Reg && o.asm_reg != o.reg && o.in_expr.is_some()) {
        insns.push(0xAA00_03E0 | ((op.reg as u32) << 16) | (op.asm_reg as u32));
    }
    assemble_block(&stripped, &mut insns)?;
    for op in ops
        .iter()
        .filter(|o| o.class == AsmRegClass::Reg && o.asm_reg != o.reg && matches!(o.dir, Dir::Out | Dir::InOut) && !o.discard)
    {
        insns.push(0xAA00_03E0 | ((op.asm_reg as u32) << 16) | (op.reg as u32));
    }

    let (mut inputs, mut in_exprs, mut outputs, mut out_exprs) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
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
    emit_asm_block(ex, call, Some(asm_idx), &in_exprs, &out_exprs, false);
    Ok(())
}

fn strip_block_comments(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(start) = rest.find("/*") {
        out.push_str(&rest[..start]);
        rest = rest[start + 2..].split_once("*/").map_or("", |(_, after)| after);
    }
    out.push_str(rest);
    out
}

fn iter_asm_lines(text: &str) -> impl Iterator<Item = &str> {
    text.lines().flat_map(|line| {
        let code = line.split_once("//").map_or(line, |(before, _)| before);
        code.split(';').map(str::trim).filter(|s| !s.is_empty() && !s.starts_with('#'))
    })
}

fn is_nop_only(template: &str) -> bool {
    iter_asm_lines(template).all(|line| line.eq_ignore_ascii_case("nop"))
}

fn is_x86_barrier_only(template: &str) -> bool {
    iter_asm_lines(template).all(|line| {
        let code = line.split_once('#').map_or(line, |(before, _)| before).trim();
        code.is_empty()
            || matches!(code.to_ascii_lowercase().as_str(), "nop" | "pause" | "rep nop" | "lfence" | "mfence" | "sfence")
    })
}

fn substitute_template(template: &str, ops: &[ParsedOp]) -> Result<String, String> {
    let mut out = String::with_capacity(template.len() + 16);
    let bytes = template.as_bytes();
    let (mut i, mut next_auto) = (0usize, 0usize);
    while i < bytes.len() {
        match bytes[i] {
            b'{' if bytes.get(i + 1) == Some(&b'{') => {
                out.push('{');
                i += 2;
            }
            b'{' => {
                let start = i + 1;
                let end = template[start..].find('}').map(|o| start + o).ok_or("unclosed `{` in asm! template")?;
                let (arg_ref, modifier) = match template[start..end].split_once(':') {
                    Some((a, m)) => (a, Some(m)),
                    None => (&template[start..end], None),
                };
                let op = if arg_ref.is_empty() {
                    let cur = next_auto;
                    next_auto += 1;
                    ops.get(cur).ok_or_else(|| format!("asm! positional operand {cur} out of range"))?
                } else if arg_ref.bytes().all(|c| c.is_ascii_digit()) {
                    let cur: usize = arg_ref.parse().map_err(|_| format!("invalid asm! operand index `{arg_ref}`"))?;
                    ops.get(cur).ok_or_else(|| format!("asm! operand index {cur} out of range"))?
                } else {
                    ops.iter()
                        .find(|o| o.name.as_deref() == Some(arg_ref))
                        .ok_or_else(|| format!("unknown asm! named operand `{arg_ref}`"))?
                };
                if let Some(val) = &op.const_val {
                    out.push_str(val);
                } else {
                    let prefix = match (op.class, modifier) {
                        (AsmRegClass::Reg, None | Some("x")) => 'x',
                        (AsmRegClass::Reg, Some("w")) => 'w',
                        (AsmRegClass::Reg, Some(m)) => return Err(format!("invalid asm! register modifier `:{m}` for `reg`")),
                        (AsmRegClass::Vreg, None | Some("v")) => 'v',
                        (AsmRegClass::Vreg, Some(m @ ("b" | "h" | "s" | "d" | "q"))) => m.as_bytes()[0] as char,
                        (AsmRegClass::Vreg, Some(m)) => return Err(format!("invalid asm! register modifier `:{m}` for `vreg`")),
                    };
                    out.push(prefix);
                    out.push_str(&op.asm_reg.to_string());
                }
                i = end + 1;
            }
            b'}' if bytes.get(i + 1) == Some(&b'}') => {
                out.push('}');
                i += 2;
            }
            b'}' => return Err("unmatched `}` in asm! template".into()),
            _ => {
                let ch = template[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
        }
    }
    Ok(out)
}

fn lookup_ci(tab: &[(&str, u32)], key: &str) -> Option<u32> {
    tab.iter().find_map(|&(k, v)| key.eq_ignore_ascii_case(k).then_some(v))
}

/// Evaluates an `asm!` `const <expr>` operand: tries `arg_string` (literals/builtins), then simple integer
/// constant expressions referencing crate `const` items (e.g. `const SHIFT_BITS`).
fn eval_asm_const(ex: &Expander, call: &Call, cr: usize, lo: usize, hi: usize) -> Result<String, String> {
    if let Ok(s) = arg_string(ex, call, lo, hi) {
        return Ok(s);
    }
    let val = eval_const_int(ex, cr, lo, hi, 0)?;
    Ok(val.to_string())
}

fn find_const_init(ex: &Expander, cr: usize, sym: u32) -> Option<(usize, usize)> {
    const CONST_INIT: u16 = 91;
    let a = &ex.arena;
    let root = ex.crates.get(cr).map_or(NONE, |c| c.root);
    let init_of = |n: usize| -> Option<(usize, usize)> {
        if ex.dead.get(n).copied().unwrap_or(1) != 0 {
            return None;
        }
        a.children(n)
            .find(|&c| a.kind(c) == CONST_INIT && ex.dead.get(c).copied().unwrap_or(1) == 0)
            .map(|c| (a.tok_lo[c] as usize, a.tok_hi[c] as usize))
    };
    if root != NONE {
        let end = a.end(root as usize).min(a.len());
        for n in (root as usize)..end {
            if a.kind(n) == k::CONST && a.payload[n] == sym
                && let Some(r) = init_of(n)
            {
                return Some(r);
            }
        }
    }
    for n in 0..a.len() {
        if a.kind(n) == k::CONST && a.payload[n] == sym && ex.crate_of(n as u32) as usize == cr
            && let Some(r) = init_of(n)
        {
            return Some(r);
        }
    }
    None
}

fn parse_rust_int_lit(bytes: &[u8]) -> Option<i128> {
    let s = String::from_utf8_lossy(bytes).replace('_', "");
    let (digits, radix) = if let Some(r) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        (r, 16)
    } else if let Some(r) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
        (r, 2)
    } else if let Some(r) = s.strip_prefix("0o").or_else(|| s.strip_prefix("0O")) {
        (r, 8)
    } else {
        (s.as_str(), 10)
    };
    let end = digits.find(|c: char| !c.is_digit(radix)).unwrap_or(digits.len());
    u128::from_str_radix(&digits[..end], radix).ok().map(|v| v as i128)
}

fn eval_const_int(ex: &Expander, cr: usize, lo: usize, hi: usize, depth: u8) -> Result<i128, String> {
    if depth >= 8 {
        return Err("asm! const expression recursion limit".into());
    }
    let (lo, hi) = ex.strip_invis_parens(lo, hi);
    if lo >= hi {
        return Err("empty asm! const expression".into());
    }
    struct P<'a> {
        ex: &'a Expander,
        cr: usize,
        pos: usize,
        hi: usize,
        depth: u8,
    }
    impl<'a> P<'a> {
        fn is_p(&self, ch: u8) -> bool {
            self.pos < self.hi && self.ex.toks.kind[self.pos] == kind::PUNCT && self.ex.toks.aux[self.pos] == ch as u32
        }
        fn is_p2(&self, a: u8, b: u8) -> bool {
            self.pos + 1 < self.hi
                && self.ex.toks.kind[self.pos] == kind::PUNCT
                && self.ex.toks.aux[self.pos] == a as u32
                && self.ex.toks.kind[self.pos + 1] == kind::PUNCT
                && self.ex.toks.aux[self.pos + 1] == b as u32
        }
        fn expr(&mut self) -> Result<i128, String> { self.bitor() }
        fn bitor(&mut self) -> Result<i128, String> {
            let mut v = self.bitxor()?;
            while self.is_p(b'|') && !self.is_p2(b'|', b'|') {
                self.pos += 1;
                v |= self.bitxor()?;
            }
            Ok(v)
        }
        fn bitxor(&mut self) -> Result<i128, String> {
            let mut v = self.bitand()?;
            while self.is_p(b'^') {
                self.pos += 1;
                v ^= self.bitand()?;
            }
            Ok(v)
        }
        fn bitand(&mut self) -> Result<i128, String> {
            let mut v = self.shift()?;
            while self.is_p(b'&') && !self.is_p2(b'&', b'&') {
                self.pos += 1;
                v &= self.shift()?;
            }
            Ok(v)
        }
        fn shift(&mut self) -> Result<i128, String> {
            let mut v = self.add()?;
            loop {
                if self.is_p2(b'<', b'<') {
                    self.pos += 2;
                    v = v.wrapping_shl(self.add()? as u32);
                } else if self.is_p2(b'>', b'>') {
                    self.pos += 2;
                    v = v.wrapping_shr(self.add()? as u32);
                } else {
                    break;
                }
            }
            Ok(v)
        }
        fn add(&mut self) -> Result<i128, String> {
            let mut v = self.mul()?;
            loop {
                if self.is_p(b'+') {
                    self.pos += 1;
                    v = v.wrapping_add(self.mul()?);
                } else if self.is_p(b'-') {
                    self.pos += 1;
                    v = v.wrapping_sub(self.mul()?);
                } else {
                    break;
                }
            }
            Ok(v)
        }
        fn mul(&mut self) -> Result<i128, String> {
            let mut v = self.cast()?;
            loop {
                if self.is_p(b'*') {
                    self.pos += 1;
                    v = v.wrapping_mul(self.cast()?);
                } else if self.is_p(b'/') {
                    self.pos += 1;
                    let r = self.cast()?;
                    if r == 0 {
                        return Err("division by zero in asm! const expression".into());
                    }
                    v = v.wrapping_div(r);
                } else if self.is_p(b'%') {
                    self.pos += 1;
                    let r = self.cast()?;
                    if r == 0 {
                        return Err("remainder by zero in asm! const expression".into());
                    }
                    v = v.wrapping_rem(r);
                } else {
                    break;
                }
            }
            Ok(v)
        }
        fn cast(&mut self) -> Result<i128, String> {
            let v = self.unary()?;
            while self.pos + 1 < self.hi
                && self.ex.toks.kind[self.pos] == kind::IDENT
                && self.ex.sym_text(self.ex.toks.aux[self.pos]) == "as"
                && self.ex.toks.kind[self.pos + 1] == kind::IDENT
            {
                self.pos += 2;
            }
            Ok(v)
        }
        fn unary(&mut self) -> Result<i128, String> {
            if self.is_p(b'-') {
                self.pos += 1;
                return Ok(self.unary()?.wrapping_neg());
            }
            if self.is_p(b'!') {
                self.pos += 1;
                return Ok(!self.unary()?);
            }
            self.atom()
        }
        fn atom(&mut self) -> Result<i128, String> {
            if self.pos >= self.hi {
                return Err("unexpected end of asm! const expression".into());
            }
            let t = &self.ex.toks;
            match t.kind[self.pos] {
                kind::OPEN_PAREN => {
                    let close = group_end(&t.view(), self.pos, self.hi);
                    let v = eval_const_int(self.ex, self.cr, self.pos + 1, close, self.depth + 1)?;
                    self.pos = close + 1;
                    Ok(v)
                }
                kind::LIT_INT => {
                    let bytes = self.ex.src.text(t.lo[self.pos], t.hi[self.pos]);
                    self.pos += 1;
                    parse_rust_int_lit(bytes).ok_or_else(|| "bad integer literal in asm! const".into())
                }
                kind::IDENT | kind::PUNCT if t.kind[self.pos] == kind::IDENT || self.is_p2(b':', b':') => {
                    if self.is_p2(b':', b':') {
                        self.pos += 2;
                    }
                    let mut last_sym = NONE;
                    while self.pos < self.hi && t.kind[self.pos] == kind::IDENT {
                        last_sym = t.aux[self.pos];
                        self.pos += 1;
                        if self.is_p2(b':', b':') {
                            self.pos += 2;
                        } else {
                            break;
                        }
                    }
                    if last_sym == NONE {
                        return Err("invalid path in asm! const expression".into());
                    }
                    let (ilo, ihi) = find_const_init(self.ex, self.cr, last_sym)
                        .ok_or_else(|| format!("unresolved asm! const `{}`", self.ex.sym_text(last_sym)))?;
                    eval_const_int(self.ex, self.cr, ilo, ihi, self.depth + 1)
                }
                _ => Err("unsupported token in asm! const expression".into()),
            }
        }
    }
    let mut p = P { ex, cr, pos: lo, hi, depth };
    let v = p.expr()?;
    if p.pos != hi {
        return Err("trailing tokens in asm! const expression".into());
    }
    Ok(v)
}

fn strip_leading_label(s: &str) -> Option<(&str, &str)> {
    let colon = s.find(':')?;
    let lbl = s[..colon].trim();
    if lbl.is_empty() || !lbl.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.') {
        return None;
    }
    // Avoid matching a colon inside an operand (label must appear before any whitespace).
    if s[..colon].bytes().any(|b| b.is_ascii_whitespace()) {
        return None;
    }
    Some((lbl, s[colon + 1..].trim()))
}

fn is_noop_directive(line: &str) -> bool {
    let head = line.split_whitespace().next().unwrap_or("");
    head.eq_ignore_ascii_case(".arch_extension") || head.eq_ignore_ascii_case(".arch")
}

fn assemble_block(stripped: &str, insns: &mut Vec<u32>) -> Result<(), String> {
    let mut labels: Vec<(usize, &str)> = Vec::new();
    let mut lines: Vec<&str> = Vec::new();
    for raw in iter_asm_lines(stripped) {
        let mut s = raw.trim();
        while let Some((lbl, rest)) = strip_leading_label(s) {
            labels.push((lines.len(), lbl));
            s = rest;
        }
        if !s.is_empty() && !is_noop_directive(s) {
            lines.push(s);
        }
    }
    for (pc, line) in lines.iter().enumerate() {
        insns.push(assemble_line_with_labels(line, pc, &labels)?);
    }
    Ok(())
}

fn resolve_label(target: &str, pc: usize, labels: &[(usize, &str)]) -> Option<i32> {
    let t = target.trim();
    if t.len() >= 2 {
        let (num, dir) = (&t[..t.len() - 1], t.as_bytes()[t.len() - 1]);
        if num.bytes().all(|b| b.is_ascii_digit()) {
            if dir == b'f' || dir == b'F' {
                return labels.iter().find(|&&(pos, name)| name == num && pos > pc).map(|&(pos, _)| pos as i32 - pc as i32);
            }
            if dir == b'b' || dir == b'B' {
                return labels.iter().rev().find(|&&(pos, name)| name == num && pos <= pc).map(|&(pos, _)| pos as i32 - pc as i32);
            }
        }
    }
    labels.iter().find(|&&(_, name)| name == t).map(|&(pos, _)| pos as i32 - pc as i32)
}

/// Assembles a single formatted AArch64 assembly instruction line into its exact 32-bit machine word.
pub fn assemble_line(line: &str) -> Result<u32, String> {
    assemble_line_with_labels(line, 0, &[])
}

fn assemble_line_with_labels(line: &str, pc: usize, labels: &[(usize, &str)]) -> Result<u32, String> {
    let line = line.trim();
    if line.is_empty() {
        return Err("empty asm! instruction".into());
    }
    let (mnem_raw, rest) = line.find(|c: char| c.is_ascii_whitespace()).map_or((line, ""), |p| (&line[..p], line[p..].trim()));
    let mnem = mnem_raw.to_ascii_lowercase();
    let ops: Vec<&str> = if rest.is_empty() { vec![] } else { rest.split(',').map(str::trim).collect() };

    let need = |n: usize| (ops.len() == n).then_some(()).ok_or_else(|| format!("expected {n} operands in `{line}`"));
    let fp = |i: usize| parse_fp_reg(ops[i]).ok_or_else(|| format!("invalid fp reg `{}` in `{line}`", ops[i]));
    let vec_r = |i: usize| parse_vec_reg(ops[i]).ok_or_else(|| format!("invalid vector reg `{}` in `{line}`", ops[i]));
    let gp = |i: usize| parse_gp_reg(ops[i]).ok_or_else(|| format!("invalid gp reg `{}` in `{line}`", ops[i]));
    let imm32 = |s: &str| parse_imm_u32(s).ok_or_else(|| format!("invalid immediate in `{line}`"));
    let cond = |i: usize| parse_cond(ops[i]).ok_or_else(|| format!("invalid condition `{}` in `{line}`", ops[i]));
    let sf = |is64: bool| if is64 { 0x8000_0000u32 } else { 0 };
    let chk_w = |ok: bool| ok.then_some(()).ok_or_else(|| format!("mismatched register widths in `{line}`"));

    const ZERO_OP: &[(&str, u32)] = &[
        ("nop", 0xD503_201F), ("yield", 0xD503_203F), ("wfe", 0xD503_205F), ("wfi", 0xD503_207F),
        ("sev", 0xD503_209F), ("sevl", 0xD503_20BF), ("csdb", 0xD503_229F), ("sb", 0xD503_30FF),
    ];
    if ops.is_empty()
        && let Some(w) = lookup_ci(ZERO_OP, &mnem)
    {
        return Ok(w);
    }

    const FP_UN: &[(&str, u32)] = &[
        ("fsqrt", 0x1E21_C000), ("frintn", 0x1E24_4000), ("frintp", 0x1E24_C000), ("frintm", 0x1E25_4000),
        ("frintz", 0x1E25_C000), ("frinta", 0x1E26_4000), ("frintx", 0x1E27_4000), ("frinti", 0x1E27_C000),
    ];
    if let Some(base) = lookup_ci(FP_UN, &mnem) {
        need(2)?;
        let ((dp, rd), (np, rn)) = (fp(0)?, fp(1)?);
        if dp != np {
            return Err(format!("mismatched fp register precisions in `{line}`"));
        }
        return Ok(base | (fp_type(dp) << 22) | (rn << 5) | rd);
    }
    const FP_BIN: &[(&str, u32)] = &[
        ("fmul", 0x1E20_0800), ("fdiv", 0x1E20_1800), ("fadd", 0x1E20_2800), ("fsub", 0x1E20_3800),
    ];
    if let Some(base) = lookup_ci(FP_BIN, &mnem) {
        need(3)?;
        let ((dp, rd), (np, rn), (mp, rm)) = (fp(0)?, fp(1)?, fp(2)?);
        if dp != np || dp != mp {
            return Err(format!("mismatched fp register precisions in `{line}`"));
        }
        return Ok(base | (fp_type(dp) << 22) | (rm << 16) | (rn << 5) | rd);
    }
    const FP_FMA: &[(&str, u32)] = &[
        ("fmadd", 0x1F00_0000), ("fmsub", 0x1F00_8000), ("fnmadd", 0x1F20_0000), ("fnmsub", 0x1F20_8000),
    ];
    if let Some(base) = lookup_ci(FP_FMA, &mnem) {
        need(4)?;
        let ((dp, rd), (np, rn), (mp, rm), (ap, ra)) = (fp(0)?, fp(1)?, fp(2)?, fp(3)?);
        if dp != np || dp != mp || dp != ap {
            return Err(format!("mismatched fp register precisions in `{line}`"));
        }
        return Ok(base | (fp_type(dp) << 22) | (rm << 16) | (ra << 10) | (rn << 5) | rd);
    }

    match mnem.as_str() {
        ".inst" | ".word" => {
            need(1)?;
            imm32(ops[0])
        }
        "clrex" => {
            let imm = match ops.as_slice() {
                [] => 15,
                [s] => imm32(s)?,
                _ => return Err(format!("expected 0 or 1 operand in `{line}`")),
            };
            (imm <= 15).then_some(0xD503_305F | (imm << 8)).ok_or_else(|| format!("clrex immediate out of range in `{line}`"))
        }
        "hint" => {
            need(1)?;
            let imm = imm32(ops[0])?;
            (imm <= 127).then_some(0xD503_201F | (imm << 5)).ok_or_else(|| format!("hint immediate out of range in `{line}`"))
        }
        "isb" if ops.is_empty() || (ops.len() == 1 && ops[0].eq_ignore_ascii_case("sy")) => Ok(0xD503_3FDF),
        "dmb" | "dsb" => {
            need(1)?;
            const BARRIERS: &[(&str, u32)] = &[
                ("oshld", 1), ("oshst", 2), ("osh", 3), ("nshld", 5), ("nshst", 6), ("nsh", 7),
                ("ishld", 9), ("ishst", 10), ("ish", 11), ("ld", 13), ("st", 14), ("sy", 15),
            ];
            let crm = lookup_ci(BARRIERS, ops[0])
                .ok_or_else(|| format!("unsupported AArch64 barrier option `{}` in `{line}`", ops[0]))?;
            Ok((if mnem == "dmb" { 0xD503_30BF } else { 0xD503_309F }) | (crm << 8))
        }
        "brk" | "svc" | "hvc" | "smc" | "udf" => {
            need(1)?;
            let imm = imm32(ops[0])?;
            if imm > 0xFFFF {
                return Err(format!("{mnem} immediate out of range in `{line}`"));
            }
            const EXC: &[(&str, u32)] = &[("brk", 0xD420_0000), ("svc", 0xD400_0001), ("hvc", 0xD400_0002), ("smc", 0xD400_0003)];
            Ok(lookup_ci(EXC, &mnem).map_or(imm, |b| b | (imm << 5)))
        }
        "fcvt" => {
            need(2)?;
            let ((dp, rd), (sp, rn)) = (fp(0)?, fp(1)?);
            (dp != sp)
                .then_some(0x1E22_4000 | (fp_type(sp) << 22) | (fp_type(dp) << 15) | (rn << 5) | rd)
                .ok_or_else(|| format!("fcvt source and destination precisions must differ in `{line}`"))
        }
        "crc32b" | "crc32h" | "crc32w" | "crc32x" | "crc32cb" | "crc32ch" | "crc32cw" | "crc32cx" => {
            need(3)?;
            let ((dw, rd), (nw, rn), (mw, rm)) = (gp(0)?, gp(1)?, gp(2)?);
            // CRC accumulator is always 32-bit Wd/Wn; only doubleword (`crc32{,c}x`) reads 64-bit Xm.
            let size = match mnem.as_bytes().last() {
                Some(b'b') => 0,
                Some(b'h') => 1,
                Some(b'w') => 2,
                _ => 3,
            };
            chk_w(!dw && !nw && mw == (size == 3))?;
            let castagnoli = u32::from(mnem.len() == 7);
            Ok(0x1AC0_4000 | sf(mw) | (rm << 16) | (castagnoli << 12) | (size << 10) | (rn << 5) | rd)
        }
        "udot" | "sdot" => {
            need(3)?;
            let ((rd, da), (rn, na), (rm, ma)) = (vec_r(0)?, vec_r(1)?, vec_r(2)?);
            // Four byte products accumulated per 32-bit lane; Q selects 2s/8b vs 4s/16b.
            let q = match (da, na, ma) {
                ("2s", "8b", "8b") => 0,
                ("4s", "16b", "16b") => 1,
                _ => return Err(format!("unsupported vector arrangement in `{line}`")),
            };
            let unsigned = u32::from(mnem == "udot");
            Ok(0x0E80_9400 | (q << 30) | (unsigned << 29) | (rm << 16) | (rn << 5) | rd)
        }
        "fcvtl" | "fcvtl2" | "fcvtn" | "fcvtn2" => {
            need(2)?;
            let ((rd, da), (rn, na)) = (vec_r(0)?, vec_r(1)?);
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
        "cmeq" | "and" | "ands" | "orr" | "eor" | "bic" | "orn" | "eon" | "tst" => {
            if mnem == "cmeq" || (mnem == "and" && ops.first().is_some_and(|s| parse_vec_reg(s).is_some())) {
                need(3)?;
                let ((rd, da), (rn, na), (rm, ma)) = (vec_r(0)?, vec_r(1)?, vec_r(2)?);
                if da != na || da != ma {
                    return Err(format!("mismatched vector arrangements in `{line}`"));
                }
                let base = match (mnem.as_str(), da) {
                    ("cmeq", "16b") => 0x6E20_8C00,
                    ("cmeq", "8b") => 0x2E20_8C00,
                    (_, "16b") => 0x4E20_1C00,
                    (_, "8b") => 0x0E20_1C00,
                    _ => return Err(format!("unsupported vector arrangement in `{line}`")),
                };
                return Ok(base | (rm << 16) | (rn << 5) | rd);
            }
            let is_tst = mnem == "tst";
            need(if is_tst { 2 } else { 3 })?;
            let (w, rd, rn, op2) = if is_tst {
                let (w, rn) = gp(0)?;
                (w, 31, rn, ops[1])
            } else {
                let ((w, rd), (wn, rn)) = (gp(0)?, gp(1)?);
                chk_w(w == wn)?;
                (w, rd, rn, ops[2])
            };
            if let Some((wm, rm)) = parse_gp_reg(op2) {
                chk_w(w == wm)?;
                const LOG_REG: &[(&str, u32)] = &[
                    ("and", 0x0A00_0000), ("bic", 0x0A20_0000), ("orr", 0x2A00_0000), ("orn", 0x2A20_0000),
                    ("eor", 0x4A00_0000), ("eon", 0x4A20_0000), ("ands", 0x6A00_0000), ("tst", 0x6A00_0000),
                ];
                return Ok(sf(w) | lookup_ci(LOG_REG, &mnem).unwrap() | (rm << 16) | (rn << 5) | rd);
            }
            const LOG_IMM: &[(&str, u32)] = &[
                ("and", 0x1200_0000), ("orr", 0x3200_0000), ("eor", 0x5200_0000), ("ands", 0x7200_0000), ("tst", 0x7200_0000),
            ];
            if let (Some(base), Some(imm)) = (lookup_ci(LOG_IMM, &mnem), parse_imm_u64(op2)) {
                let (n, immr, imms) = encode_logical_imm(imm, w)
                    .ok_or_else(|| format!("logical immediate `{op2}` cannot be encoded in `{line}`"))?;
                return Ok(sf(w) | base | (n << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd);
            }
            Err(format!("invalid operand `{op2}` in `{line}`"))
        }
        "mvn" | "mov" => {
            need(2)?;
            let (w, rd) = gp(0)?;
            if let Some((wm, rm)) = parse_gp_reg(ops[1]) {
                chk_w(w == wm)?;
                return Ok(sf(w) | (if mnem == "mvn" { 0x2A20_03E0 } else { 0x2A00_03E0 }) | (rm << 16) | rd);
            }
            if mnem == "mov"
                && let Some(raw) = parse_imm_i64_or_u64(ops[1])
            {
                let width_mask = if w { u64::MAX } else { u32::MAX as u64 };
                let val = raw & width_mask;
                let max_hw = if w { 4u32 } else { 2u32 };
                for hw in 0..max_hw {
                    if (val & !(0xFFFFu64 << (hw * 16))) == 0 {
                        let imm16 = ((val >> (hw * 16)) & 0xFFFF) as u32;
                        return Ok(sf(w) | 0x5280_0000 | (hw << 21) | (imm16 << 5) | rd);
                    }
                }
                let inv = (!val) & width_mask;
                for hw in 0..max_hw {
                    if (inv & !(0xFFFFu64 << (hw * 16))) == 0 {
                        let imm16 = ((inv >> (hw * 16)) & 0xFFFF) as u32;
                        return Ok(sf(w) | 0x1280_0000 | (hw << 21) | (imm16 << 5) | rd);
                    }
                }
                if let Some((n, immr, imms)) = encode_logical_imm(val, w) {
                    return Ok(sf(w) | 0x3200_0000 | (n << 22) | (immr << 16) | (imms << 10) | (31 << 5) | rd);
                }
                return Err(format!("mov immediate `{}` cannot be encoded in `{line}`", ops[1]));
            }
            Err(format!("invalid operand `{}` in `{line}`", ops[1]))
        }
        "movz" | "movn" | "movk" => {
            if !matches!(ops.len(), 2 | 3) {
                return Err(format!("expected 2 or 3 operands in `{line}`"));
            }
            let (w, rd) = gp(0)?;
            let imm16 = imm32(ops[1])?;
            if imm16 > 0xFFFF {
                return Err(format!("{mnem} immediate out of 16-bit range in `{line}`"));
            }
            let hw = if ops.len() == 3 {
                let s = ops[2].trim();
                let sh_s = s.strip_prefix("lsl").or_else(|| s.strip_prefix("LSL"))
                    .ok_or_else(|| format!("expected `lsl #shift` in `{line}`"))?;
                let sh = imm32(sh_s)?;
                if sh % 16 != 0 || sh >= if w { 64 } else { 32 } {
                    return Err(format!("invalid {mnem} shift in `{line}`"));
                }
                sh / 16
            } else {
                0
            };
            let base = match mnem.as_str() {
                "movz" => 0x5280_0000,
                "movn" => 0x1280_0000,
                _ => 0x7280_0000,
            };
            Ok(sf(w) | base | (hw << 21) | (imm16 << 5) | rd)
        }
        "lsl" | "lsr" | "asr" | "ror" | "lslv" | "lsrv" | "asrv" | "rorv" => {
            need(3)?;
            let ((w, rd), (wn, rn)) = (gp(0)?, gp(1)?);
            chk_w(w == wn)?;
            if let Some((wm, rm)) = parse_gp_reg(ops[2]) {
                chk_w(w == wm)?;
                let op2 = match mnem.as_str() {
                    "lsl" | "lslv" => 0u32,
                    "lsr" | "lsrv" => 1,
                    "asr" | "asrv" => 2,
                    _ => 3,
                };
                return Ok(sf(w) | 0x1AC0_2000 | (rm << 16) | (op2 << 10) | (rn << 5) | rd);
            }
            let width = if w { 64u32 } else { 32u32 };
            let shift = imm32(ops[2])?;
            if shift >= width {
                return Err(format!("shift immediate out of range in `{line}`"));
            }
            let n_bit = u32::from(w) << 22;
            match mnem.as_str() {
                "lsl" => {
                    if shift == 0 {
                        Ok(sf(w) | 0x2A00_03E0 | (rn << 16) | rd)
                    } else {
                        Ok(sf(w) | 0x5300_0000 | n_bit | ((width - shift) << 16) | ((width - 1 - shift) << 10) | (rn << 5) | rd)
                    }
                }
                "lsr" => Ok(sf(w) | 0x5300_0000 | n_bit | (shift << 16) | ((width - 1) << 10) | (rn << 5) | rd),
                "asr" => Ok(sf(w) | 0x1300_0000 | n_bit | (shift << 16) | ((width - 1) << 10) | (rn << 5) | rd),
                "ror" => Ok(sf(w) | 0x1380_0000 | n_bit | (rn << 16) | (shift << 10) | (rn << 5) | rd),
                _ => Err(format!("register operand required for `{mnem}` in `{line}`")),
            }
        }
        "ldp" | "stp" => {
            if !matches!(ops.len(), 3 | 4) {
                return Err(format!("expected 3 or 4 operands in `{line}`"));
            }
            let ((w1, rt1), (w2, rt2)) = (gp(0)?, gp(1)?);
            chk_w(w1 == w2)?;
            let (base_s, off) = if ops.len() == 3 {
                let inner = ops[2]
                    .strip_prefix('[')
                    .and_then(|s| s.strip_suffix(']'))
                    .ok_or_else(|| format!("invalid memory operand `{}` in `{line}`", ops[2]))?;
                (inner, 0i64)
            } else {
                let base_s = ops[2]
                    .strip_prefix('[')
                    .ok_or_else(|| format!("invalid memory operand `{}` in `{line}`", ops[2]))?;
                let imm_s = ops[3]
                    .strip_suffix(']')
                    .ok_or_else(|| format!("invalid memory operand `{}` in `{line}`", ops[3]))?;
                let raw = parse_imm_i64_or_u64(imm_s).ok_or_else(|| format!("invalid immediate in `{line}`"))?;
                (base_s, raw as i64)
            };
            let rn = parse_base_reg(base_s).ok_or_else(|| format!("invalid base reg `{base_s}` in `{line}`"))?;
            let scale = if w1 { 8i64 } else { 4i64 };
            if off % scale != 0 || !(-64..=63).contains(&(off / scale)) {
                return Err(format!("memory offset out of range in `{line}`"));
            }
            let imm7 = ((off / scale) as i32 as u32) & 0x7F;
            let base = (if w1 { 0xA900_0000u32 } else { 0x2900_0000 }) | if mnem == "ldp" { 0x0040_0000 } else { 0 };
            Ok(base | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1)
        }
        "ldiapp" | "stilp" => {
            need(3)?;
            let ((w1, rt1), (w2, rt2)) = (gp(0)?, gp(1)?);
            chk_w(w1 == w2)?;
            let rn = parse_mem_base(ops[2], line)?;
            let base = (if w1 { 0xD900_1800u32 } else { 0x9900_1800 }) | if mnem == "ldiapp" { 0x0040_0000 } else { 0 };
            Ok(base | (rt2 << 16) | (rn << 5) | rt1)
        }
        "ldar" | "ldarb" | "ldarh" | "stlr" | "stlrb" | "stlrh" => {
            need(2)?;
            let (wt, rt) = gp(0)?;
            let rn = parse_mem_base(ops[1], line)?;
            let size: u32 = match mnem.as_bytes().last() {
                Some(b'b') => { chk_w(!wt)?; 0 }
                Some(b'h') => { chk_w(!wt)?; 1 }
                _ => if wt { 3 } else { 2 },
            };
            let base = if mnem.starts_with("ld") { 0x08DF_FC00u32 } else { 0x089F_FC00 };
            Ok((size << 30) | base | (rn << 5) | rt)
        }
        "ldxp" | "ldaxp" => {
            need(3)?;
            let ((w1, rt1), (w2, rt2)) = (gp(0)?, gp(1)?);
            chk_w(w1 == w2)?;
            let rn = parse_mem_base(ops[2], line)?;
            let o0 = u32::from(mnem == "ldaxp");
            Ok((if w1 { 0xC87F_0000 } else { 0x887F_0000 }) | (o0 << 15) | (rt2 << 10) | (rn << 5) | rt1)
        }
        "stxp" | "stlxp" => {
            need(4)?;
            let ((ws, rs), (w1, rt1), (w2, rt2)) = (gp(0)?, gp(1)?, gp(2)?);
            chk_w(!ws && w1 == w2)?;
            let rn = parse_mem_base(ops[3], line)?;
            let o0 = u32::from(mnem == "stlxp");
            Ok((if w1 { 0xC820_0000 } else { 0x8820_0000 }) | (rs << 16) | (o0 << 15) | (rt2 << 10) | (rn << 5) | rt1)
        }
        "ldxr" | "ldaxr" | "ldxrb" | "ldaxrb" | "ldxrh" | "ldaxrh" => {
            need(2)?;
            let (wt, rt) = gp(0)?;
            let rn = parse_mem_base(ops[1], line)?;
            let size: u32 = match mnem.as_bytes().last() {
                Some(b'b') => { chk_w(!wt)?; 0 }
                Some(b'h') => { chk_w(!wt)?; 1 }
                _ => if wt { 3 } else { 2 },
            };
            let o0 = u32::from(mnem.starts_with("lda"));
            Ok((size << 30) | 0x085F_7C00 | (o0 << 15) | (rn << 5) | rt)
        }
        "stxr" | "stlxr" | "stxrb" | "stlxrb" | "stxrh" | "stlxrh" => {
            need(3)?;
            let ((ws, rs), (wt, rt)) = (gp(0)?, gp(1)?);
            chk_w(!ws)?;
            let rn = parse_mem_base(ops[2], line)?;
            let size: u32 = match mnem.as_bytes().last() {
                Some(b'b') => { chk_w(!wt)?; 0 }
                Some(b'h') => { chk_w(!wt)?; 1 }
                _ => if wt { 3 } else { 2 },
            };
            let o0 = u32::from(mnem.starts_with("stl"));
            Ok((size << 30) | 0x0800_7C00 | (rs << 16) | (o0 << 15) | (rn << 5) | rt)
        }
        "casp" | "caspa" | "caspl" | "caspal" => {
            need(5)?;
            let ((ws, rs), (ws2, rs2), (wt, rt), (wt2, rt2)) = (gp(0)?, gp(1)?, gp(2)?, gp(3)?);
            chk_w(ws == ws2 && ws == wt && ws == wt2)?;
            if rs & 1 != 0 || rs2 != rs + 1 || rt & 1 != 0 || rt2 != rt + 1 {
                return Err(format!("casp requires even/odd register pairs in `{line}`"));
            }
            let rn = parse_mem_base(ops[4], line)?;
            let suffix = &mnem[4..];
            let l_bit = u32::from(suffix.contains('a'));
            let o0 = u32::from(suffix.contains('l'));
            Ok((if ws { 0x4820_7C00 } else { 0x0820_7C00 }) | (l_bit << 22) | (rs << 16) | (o0 << 15) | (rn << 5) | rt)
        }
        "cas" | "casa" | "casl" | "casal"
        | "casb" | "casab" | "caslb" | "casalb"
        | "cash" | "casah" | "caslh" | "casalh" => {
            need(3)?;
            let ((ws, rs), (wt, rt)) = (gp(0)?, gp(1)?);
            chk_w(ws == wt)?;
            let rn = parse_mem_base(ops[2], line)?;
            let (core, size): (&str, u32) = match mnem.as_bytes().last() {
                Some(b'b') => { chk_w(!ws)?; (&mnem[..mnem.len() - 1], 0) }
                Some(b'h') => { chk_w(!ws)?; (&mnem[..mnem.len() - 1], 1) }
                _ => (&mnem, if ws { 3 } else { 2 }),
            };
            let suffix = &core[3..];
            let l_bit = u32::from(suffix.contains('a'));
            let o0 = u32::from(suffix.contains('l'));
            Ok((size << 30) | 0x08A0_7C00 | (l_bit << 22) | (rs << 16) | (o0 << 15) | (rn << 5) | rt)
        }
        "ldclrp" | "ldclrpa" | "ldclrpl" | "ldclrpal"
        | "ldsetp" | "ldsetpa" | "ldsetpl" | "ldsetpal"
        | "swpp" | "swppa" | "swppl" | "swppal" => {
            need(3)?;
            let ((w1, rt1), (w2, rt2)) = (gp(0)?, gp(1)?);
            chk_w(w1 && w2)?;
            let rn = parse_mem_base(ops[2], line)?;
            let (opc, suffix): (u32, &str) = if let Some(s) = mnem.strip_prefix("ldclrp") {
                (1, s)
            } else if let Some(s) = mnem.strip_prefix("ldsetp") {
                (3, s)
            } else {
                (8, &mnem[4..])
            };
            let a_bit = u32::from(suffix.contains('a'));
            let r_bit = u32::from(suffix.contains('l'));
            Ok(0x1920_0000 | (a_bit << 23) | (r_bit << 22) | (rt2 << 16) | (opc << 12) | (rn << 5) | rt1)
        }
        "ldrb" | "ldrh" | "ldr" | "strb" | "strh" | "str" => {
            if !matches!(ops.len(), 2 | 3) {
                return Err(format!("expected 2 or 3 operands in `{line}`"));
            }
            let (wt, rt) = gp(0)?;
            let is_load = mnem.starts_with("ldr");
            let size: u32 = match mnem.as_str() {
                "ldrb" | "strb" => {
                    chk_w(!wt)?;
                    0
                }
                "ldrh" | "strh" => {
                    chk_w(!wt)?;
                    1
                }
                _ => if wt { 3 } else { 2 },
            };
            let opc = u32::from(is_load) << 22;
            if ops.len() == 2 {
                let inner = ops[1]
                    .strip_prefix('[')
                    .and_then(|s| s.strip_suffix(']'))
                    .ok_or_else(|| format!("invalid memory operand `{}` in `{line}`", ops[1]))?;
                let rn = parse_base_reg(inner).ok_or_else(|| format!("invalid base reg `{inner}` in `{line}`"))?;
                return Ok((size << 30) | 0x3900_0000 | opc | (rn << 5) | rt);
            }
            let base_s = ops[1]
                .strip_prefix('[')
                .ok_or_else(|| format!("invalid memory operand `{}` in `{line}`", ops[1]))?;
            let idx_s = ops[2]
                .strip_suffix(']')
                .ok_or_else(|| format!("invalid memory operand `{}` in `{line}`", ops[2]))?
                .trim();
            let rn = parse_base_reg(base_s).ok_or_else(|| format!("invalid base reg `{base_s}` in `{line}`"))?;
            if let Some((wm, rm)) = parse_gp_reg(idx_s) {
                if !wm {
                    return Err(format!("expected 64-bit index register `{idx_s}` in `{line}`"));
                }
                return Ok((size << 30) | 0x3820_6800 | opc | (rm << 16) | (rn << 5) | rt);
            }
            let off = imm32(idx_s)?;
            let align_mask = (1u32 << size) - 1;
            if (off & align_mask) != 0 || (off >> size) >= (1 << 12) {
                return Err(format!("memory offset out of range in `{line}`"));
            }
            Ok((size << 30) | 0x3900_0000 | opc | ((off >> size) << 10) | (rn << 5) | rt)
        }
        "b" => {
            need(1)?;
            let delta = resolve_label(ops[0], pc, labels)
                .ok_or_else(|| format!("unresolved asm! branch label `{}` in `{line}`", ops[0]))?;
            if !(-(1 << 25)..(1 << 25)).contains(&delta) {
                return Err(format!("branch target out of range in `{line}`"));
            }
            Ok(0x1400_0000 | ((delta as u32) & 0x03FF_FFFF))
        }
        s if s.starts_with("b.") => {
            need(1)?;
            let c = parse_cond(&s[2..]).ok_or_else(|| format!("invalid branch condition `{s}` in `{line}`"))?;
            let delta = resolve_label(ops[0], pc, labels)
                .ok_or_else(|| format!("unresolved asm! branch label `{}` in `{line}`", ops[0]))?;
            if !(-(1 << 18)..(1 << 18)).contains(&delta) {
                return Err(format!("conditional branch target out of range in `{line}`"));
            }
            Ok(0x5400_0000 | (((delta as u32) & 0x7_FFFF) << 5) | c)
        }
        "cbz" | "cbnz" => {
            need(2)?;
            let (w, rt) = gp(0)?;
            let delta = resolve_label(ops[1], pc, labels)
                .ok_or_else(|| format!("unresolved asm! branch label `{}` in `{line}`", ops[1]))?;
            if !(-(1 << 18)..(1 << 18)).contains(&delta) {
                return Err(format!("{mnem} target out of range in `{line}`"));
            }
            let base = if mnem == "cbnz" { 0x3500_0000 } else { 0x3400_0000 };
            Ok(sf(w) | base | (((delta as u32) & 0x7_FFFF) << 5) | rt)
        }
        "tbz" | "tbnz" => {
            need(3)?;
            let (w, rt) = gp(0)?;
            let bit = imm32(ops[1])?;
            if bit >= if w { 64 } else { 32 } {
                return Err(format!("{mnem} bit index out of range in `{line}`"));
            }
            let delta = resolve_label(ops[2], pc, labels)
                .ok_or_else(|| format!("unresolved asm! branch label `{}` in `{line}`", ops[2]))?;
            if !(-(1 << 13)..(1 << 13)).contains(&delta) {
                return Err(format!("{mnem} target out of range in `{line}`"));
            }
            let base = if mnem == "tbnz" { 0x3700_0000 } else { 0x3600_0000 };
            Ok(((bit >> 5) << 31) | base | ((bit & 31) << 19) | (((delta as u32) & 0x3FFF) << 5) | rt)
        }
        "cmp" | "cmn" | "add" | "sub" | "adds" | "subs" => {
            let is_cmp = matches!(mnem.as_str(), "cmp" | "cmn");
            need(if is_cmp { 2 } else { 3 })?;
            let (w, rd, rn, op2) = if is_cmp {
                let (w, rn) = gp(0)?;
                (w, 31, rn, ops[1])
            } else {
                let ((w, rd), (wn, rn)) = (gp(0)?, gp(1)?);
                chk_w(w == wn)?;
                (w, rd, rn, ops[2])
            };
            let hi = sf(w)
                | (if matches!(mnem.as_str(), "sub" | "subs" | "cmp") { 0x4000_0000 } else { 0 })
                | (if matches!(mnem.as_str(), "adds" | "subs" | "cmp" | "cmn") { 0x2000_0000 } else { 0 });
            if let Some((wm, rm)) = parse_gp_reg(op2) {
                chk_w(w == wm)?;
                return Ok(0x0B00_0000 | hi | (rm << 16) | (rn << 5) | rd);
            }
            if let Some(imm) = parse_imm_u32(op2) {
                return (imm < (1 << 12))
                    .then_some(0x1100_0000 | hi | (imm << 10) | (rn << 5) | rd)
                    .ok_or_else(|| format!("immediate out of 12-bit range in `{line}`"));
            }
            Err(format!("invalid operand `{op2}` in `{line}`"))
        }
        "adc" | "adcs" | "sbc" | "sbcs" => {
            need(3)?;
            let ((w, rd), (wn, rn), (wm, rm)) = (gp(0)?, gp(1)?, gp(2)?);
            chk_w(w == wn && w == wm)?;
            const OPS: &[(&str, u32)] = &[("adc", 0x1A00_0000), ("adcs", 0x3A00_0000), ("sbc", 0x5A00_0000), ("sbcs", 0x7A00_0000)];
            Ok(sf(w) | lookup_ci(OPS, &mnem).unwrap() | (rm << 16) | (rn << 5) | rd)
        }
        "neg" | "negs" | "ngc" | "ngcs" => {
            need(2)?;
            let ((w, rd), (wm, rm)) = (gp(0)?, gp(1)?);
            chk_w(w == wm)?;
            const OPS: &[(&str, u32)] = &[("neg", 0x4B00_03E0), ("negs", 0x6B00_03E0), ("ngc", 0x5A00_03E0), ("ngcs", 0x7A00_03E0)];
            Ok(sf(w) | lookup_ci(OPS, &mnem).unwrap() | (rm << 16) | rd)
        }
        "ccmp" | "ccmn" => {
            need(4)?;
            let (w, rn) = gp(0)?;
            let nzcv = imm32(ops[2])?;
            if nzcv > 15 {
                return Err(format!("{mnem} nzcv immediate out of range in `{line}`"));
            }
            let base = sf(w) | (if mnem == "ccmp" { 0x7A40_0000 } else { 0x3A40_0000 }) | (cond(3)? << 12) | (rn << 5) | nzcv;
            if let Some((wm, rm)) = parse_gp_reg(ops[1]) {
                chk_w(w == wm)?;
                return Ok(base | (rm << 16));
            }
            let imm5 = imm32(ops[1])?;
            if imm5 > 31 {
                return Err(format!("{mnem} immediate out of range in `{line}`"));
            }
            Ok(base | (imm5 << 16) | 0x0800)
        }
        "csel" | "csinc" | "csinv" | "csneg" => {
            need(4)?;
            let ((w, rd), (wn, rn), (wm, rm)) = (gp(0)?, gp(1)?, gp(2)?);
            chk_w(w == wn && w == wm)?;
            const OPS: &[(&str, u32)] = &[("csel", 0x1A80_0000), ("csinc", 0x1A80_0400), ("csinv", 0x5A80_0000), ("csneg", 0x5A80_0400)];
            Ok(sf(w) | lookup_ci(OPS, &mnem).unwrap() | (rm << 16) | (cond(3)? << 12) | (rn << 5) | rd)
        }
        "cset" | "csetm" => {
            need(2)?;
            let (w, rd) = gp(0)?;
            Ok(sf(w) | (if mnem == "cset" { 0x1A9F_07E0 } else { 0x5A9F_03E0 }) | ((cond(1)? ^ 1) << 12) | rd)
        }
        "cinc" | "cinv" | "cneg" => {
            need(3)?;
            let ((w, rd), (wn, rn)) = (gp(0)?, gp(1)?);
            chk_w(w == wn)?;
            const OPS: &[(&str, u32)] = &[("cinc", 0x1A80_0400), ("cinv", 0x5A80_0000), ("cneg", 0x5A80_0400)];
            Ok(sf(w) | lookup_ci(OPS, &mnem).unwrap() | (rn << 16) | ((cond(2)? ^ 1) << 12) | (rn << 5) | rd)
        }
        "shrn" => {
            need(3)?;
            let ((rd, da), (rn, na)) = (vec_r(0)?, vec_r(1)?);
            let shift = imm32(ops[2])?;
            let esize: u32 = match (da, na) {
                ("8b", "8h") => 8,
                ("4h", "4s") => 16,
                ("2s", "2d") => 32,
                _ => return Err(format!("unsupported shrn vector arrangement in `{line}`")),
            };
            (shift > 0 && shift <= esize)
                .then_some(0x0F00_8400 | (((esize << 1) - shift) << 16) | (rn << 5) | rd)
                .ok_or_else(|| format!("shrn shift out of range in `{line}`"))
        }
        "fmov" => {
            need(2)?;
            if let (Some((dp, rd)), Some((sp, rn))) = (parse_fp_reg(ops[0]), parse_fp_reg(ops[1])) {
                return (dp == sp)
                    .then_some(0x1E20_4000 | (fp_type(dp) << 22) | (rn << 5) | rd)
                    .ok_or_else(|| format!("mismatched fp widths in `{line}`"));
            }
            let (p, w, dir, rn, rd) = match (parse_fp_reg(ops[0]), parse_gp_reg(ops[1]), parse_gp_reg(ops[0]), parse_fp_reg(ops[1])) {
                (Some((p, rd)), Some((w, rn)), _, _) => (p, w, 0x0001_0000u32, rn, rd),
                (_, _, Some((w, rd)), Some((p, rn))) => (p, w, 0u32, rn, rd),
                _ => return Err(format!("unsupported fmov operands in `{line}`")),
            };
            let base = match (p, w) {
                ('s', false) => 0x1E26_0000,
                ('d', true) => 0x9E66_0000,
                ('h', false) => 0x1EE6_0000,
                _ => return Err(format!("unsupported fmov register pair in `{line}`")),
            };
            Ok(base | dir | (rn << 5) | rd)
        }
        "mul" | "umull" | "smull" | "umulh" | "smulh" => {
            need(3)?;
            let ((wd, rd), (wn, rn), (wm, rm)) = (gp(0)?, gp(1)?, gp(2)?);
            let base = match mnem.as_str() {
                "mul" => {
                    chk_w(wd == wn && wd == wm)?;
                    sf(wd) | 0x1B00_7C00
                }
                "umull" | "smull" => {
                    chk_w(wd && !wn && !wm)?;
                    if mnem == "umull" { 0x9BA0_7C00 } else { 0x9B20_7C00 }
                }
                _ => {
                    chk_w(wd && wn && wm)?;
                    if mnem == "umulh" { 0x9BC0_7C00 } else { 0x9B40_7C00 }
                }
            };
            Ok(base | (rm << 16) | (rn << 5) | rd)
        }
        "madd" | "msub" | "umaddl" | "umsubl" | "smaddl" | "smsubl" => {
            need(4)?;
            let ((wd, rd), (wn, rn), (wm, rm), (wa, ra)) = (gp(0)?, gp(1)?, gp(2)?, gp(3)?);
            let base = match mnem.as_str() {
                "madd" | "msub" => {
                    chk_w(wd == wn && wd == wm && wd == wa)?;
                    sf(wd) | 0x1B00_0000 | if mnem == "msub" { 0x8000 } else { 0 }
                }
                _ => {
                    chk_w(wd && !wn && !wm && wa)?;
                    const M4: &[(&str, u32)] = &[
                        ("umaddl", 0x9BA0_0000), ("umsubl", 0x9BA0_8000),
                        ("smaddl", 0x9B20_0000), ("smsubl", 0x9B20_8000),
                    ];
                    lookup_ci(M4, &mnem).unwrap()
                }
            };
            Ok(base | (rm << 16) | (ra << 10) | (rn << 5) | rd)
        }
        "mrs" | "msr" => {
            need(2)?;
            const SYSREGS: &[(&str, u32)] = &[
                ("cntvct_el0", 0x3_E040), ("cntfrq_el0", 0x3_E000), ("tpidr_el0", 0x3_D040), ("tpidrro_el0", 0x3_D060),
                ("fpcr", 0x3_4400), ("fpsr", 0x3_4420), ("dit", 0x3_42A0), ("nzcv", 0x3_4200), ("daif", 0x3_4220),
                ("dczid_el0", 0x3_00E0), ("ctr_el0", 0x3_0020), ("midr_el1", 0x0_0000), ("mpidr_el1", 0x0_00A0),
                ("currentel", 0x0_4240),
                ("id_aa64isar0_el1", 0x0_0600), ("id_aa64isar1_el1", 0x0_0620),
                ("id_aa64isar2_el1", 0x0_0640), ("id_aa64isar3_el1", 0x0_0660),
                ("id_aa64mmfr2_el1", 0x0_0740),
            ];
            if mnem == "mrs" {
                let (w, rd) = gp(0)?;
                if !w {
                    return Err(format!("mrs destination must be 64-bit x-register in `{line}`"));
                }
                let enc = lookup_ci(SYSREGS, ops[1])
                    .ok_or_else(|| format!("unsupported AArch64 sysreg `{}` in `{line}`", ops[1]))?;
                return Ok(0xD538_0000 | enc | rd);
            }
            if ops[0].eq_ignore_ascii_case("dit")
                && let Some(imm) = parse_imm_u32(ops[1])
            {
                return (imm <= 15)
                    .then_some(0xD503_405F | (imm << 8))
                    .ok_or_else(|| format!("msr dit immediate out of range in `{line}`"));
            }
            let (w, rn) = gp(1)?;
            if !w {
                return Err(format!("msr source must be 64-bit x-register in `{line}`"));
            }
            const WRITABLE: &[&str] = &["tpidr_el0", "fpcr", "fpsr", "dit", "nzcv", "daif"];
            let enc = WRITABLE
                .iter()
                .any(|w| ops[0].eq_ignore_ascii_case(w))
                .then(|| lookup_ci(SYSREGS, ops[0]))
                .flatten()
                .ok_or_else(|| format!("unsupported AArch64 sysreg `{}` in `{line}`", ops[0]))?;
            Ok(0xD518_0000 | enc | rn)
        }
        "prfm" => {
            if !matches!(ops.len(), 2 | 3) {
                return Err(format!("expected 2 or 3 operands in `{line}`"));
            }
            const PRFOPS: &[(&str, u32)] = &[
                ("pldl1keep", 0), ("pldl1strm", 1), ("pldl2keep", 2), ("pldl2strm", 3), ("pldl3keep", 4), ("pldl3strm", 5),
                ("plil1keep", 8), ("plil1strm", 9), ("plil2keep", 10), ("plil2strm", 11), ("plil3keep", 12), ("plil3strm", 13),
                ("pstl1keep", 16), ("pstl1strm", 17), ("pstl2keep", 18), ("pstl2strm", 19), ("pstl3keep", 20), ("pstl3strm", 21),
            ];
            let prfop = lookup_ci(PRFOPS, ops[0])
                .or_else(|| parse_imm_u32(ops[0]).filter(|&v| v < 32))
                .ok_or_else(|| format!("unsupported AArch64 prfm op `{}` in `{line}`", ops[0]))?;
            let (base_s, imm) = if ops.len() == 2 {
                let inner = ops[1].strip_prefix('[').and_then(|s| s.strip_suffix(']'))
                    .ok_or_else(|| format!("invalid prfm address `{}` in `{line}`", ops[1]))?;
                (inner.trim(), 0u32)
            } else {
                let base_s = ops[1].strip_prefix('[').ok_or_else(|| format!("invalid prfm address `{}` in `{line}`", ops[1]))?;
                let imm_s = ops[2].strip_suffix(']').ok_or_else(|| format!("invalid prfm address `{}` in `{line}`", ops[2]))?;
                let off = imm32(imm_s)?;
                if off & 7 != 0 || (off >> 3) >= (1 << 12) {
                    return Err(format!("prfm offset out of range in `{line}`"));
                }
                (base_s.trim(), off >> 3)
            };
            let rn = parse_base_reg(base_s).ok_or_else(|| format!("invalid base reg `{base_s}` in `{line}`"))?;
            Ok(0xF980_0000 | (imm << 10) | (rn << 5) | prfop)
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
    for (name, res) in [("xzr", (true, 31)), ("wzr", (false, 31)), ("fp", (true, 29)), ("lr", (true, 30))] {
        if s.eq_ignore_ascii_case(name) {
            return Some(res);
        }
    }
    let is64 = match s.as_bytes().first()?.to_ascii_lowercase() {
        b'x' => true,
        b'w' => false,
        _ => return None,
    };
    s[1..].parse::<u32>().ok().filter(|&n| n < 31).map(|n| (is64, n))
}

fn parse_base_reg(s: &str) -> Option<u32> {
    let s = s.trim();
    if s.eq_ignore_ascii_case("sp") {
        return Some(31);
    }
    parse_gp_reg(s).filter(|&(is64, r)| is64 && r < 31).map(|(_, r)| r)
}

fn parse_mem_base(op: &str, line: &str) -> Result<u32, String> {
    let inner = op
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or_else(|| format!("invalid memory operand `{op}` in `{line}`"))?;
    parse_base_reg(inner).ok_or_else(|| format!("invalid base reg `{inner}` in `{line}`"))
}

fn parse_fp_reg(s: &str) -> Option<(char, u32)> {
    let s = s.trim();
    let p = s.as_bytes().first()?.to_ascii_lowercase() as char;
    matches!(p, 'h' | 's' | 'd').then(|| s[1..].parse::<u32>().ok().filter(|&n| n < 32).map(|n| (p, n))).flatten()
}

fn parse_vec_reg(s: &str) -> Option<(u32, &'static str)> {
    let (reg, arr) = s.trim().split_once('.')?;
    if reg.as_bytes().first()?.to_ascii_lowercase() != b'v' {
        return None;
    }
    let n = reg[1..].parse::<u32>().ok().filter(|&n| n < 32)?;
    let arr = ["8b", "16b", "4h", "8h", "2s", "4s", "2d"].into_iter().find(|a| a.eq_ignore_ascii_case(arr))?;
    Some((n, arr))
}

fn parse_imm_u32(s: &str) -> Option<u32> {
    parse_imm_u64(s).and_then(|v| u32::try_from(v).ok())
}

fn parse_imm_u64(s: &str) -> Option<u64> {
    let s = s.trim().strip_prefix('#').unwrap_or(s.trim()).trim();
    for (p0, p1, radix) in [("0x", "0X", 16), ("0b", "0B", 2), ("0o", "0O", 8)] {
        if let Some(d) = s.strip_prefix(p0).or_else(|| s.strip_prefix(p1)) {
            return u64::from_str_radix(d, radix).ok();
        }
    }
    s.parse::<u64>().ok()
}

fn parse_imm_i64_or_u64(s: &str) -> Option<u64> {
    let s = s.trim().strip_prefix('#').unwrap_or(s.trim()).trim();
    if let Some(rest) = s.strip_prefix('-') {
        return parse_imm_u64(rest).map(|v| v.wrapping_neg());
    }
    parse_imm_u64(s)
}

fn parse_cond(s: &str) -> Option<u32> {
    const CONDS: &[(&str, u32)] = &[
        ("eq", 0), ("ne", 1), ("cs", 2), ("hs", 2), ("cc", 3), ("lo", 3), ("mi", 4), ("pl", 5),
        ("vs", 6), ("vc", 7), ("hi", 8), ("ls", 9), ("ge", 10), ("lt", 11), ("gt", 12), ("le", 13), ("al", 14), ("nv", 15),
    ];
    lookup_ci(CONDS, s.trim())
}

/// Encodes an AArch64 logical bitmask immediate into `(N, immr, imms)` (ARMv8 ARM `EncodeBitMasks`).
fn encode_logical_imm(val: u64, is64: bool) -> Option<(u32, u32, u32)> {
    if !is64 && val > u32::MAX as u64 {
        return None;
    }
    let val = if is64 { val } else { val | (val << 32) };
    if val == 0 || val == u64::MAX {
        return None;
    }
    let mut esize = if is64 { 64u32 } else { 32u32 };
    while esize > 2 {
        let half = esize / 2;
        let mask = (1u64 << half) - 1;
        if (val & mask) != ((val >> half) & mask) {
            break;
        }
        esize = half;
    }
    let mask = if esize == 64 { u64::MAX } else { (1u64 << esize) - 1 };
    let v = val & mask;
    if v == 0 || v == mask {
        return None;
    }
    let (ones, r) = if (v & 1) == 0 {
        let tz = v.trailing_zeros();
        let ones = (v >> tz).trailing_ones();
        if (v >> tz) != (1u64 << ones) - 1 {
            return None;
        }
        (ones, (esize - tz) % esize)
    } else {
        let inv = (!v) & mask;
        let tz = inv.trailing_zeros();
        let zeros = (inv >> tz).trailing_ones();
        if (inv >> tz) != (1u64 << zeros) - 1 {
            return None;
        }
        (esize - zeros, (esize - (tz + zeros)) % esize)
    };
    Some((u32::from(esize == 64), r, (!((esize << 1) - 1) & 0x3F) | (ones - 1)))
}

/// Emits the marker block directly into `ex.toks` without allocating new hygiene contexts.
fn emit_asm_block(
    ex: &mut Expander,
    call: &Call,
    asm_idx: Option<usize>,
    in_exprs: &[(usize, usize)],
    out_exprs: &[(usize, usize)],
    emit_never: bool,
) {
    let t = call.path_tok as usize;
    let (sp0, sp1, ctx) = (ex.toks.lo[t], ex.toks.hi[t], ex.toks.ctx[t]);
    let emit_s = |ex: &mut Expander, toks: &[&str]| {
        for &tok in toks {
            match tok {
                "(" => { ex.toks.push(kind::OPEN_PAREN, 0, sp0, sp1, b'(' as u32, 0); }
                ")" => { ex.toks.push(kind::CLOSE_PAREN, 0, sp0, sp1, b')' as u32, 0); }
                "{" => { ex.toks.push(kind::OPEN_BRACE, 0, sp0, sp1, b'{' as u32, 0); }
                "}" => { ex.toks.push(kind::CLOSE_BRACE, 0, sp0, sp1, b'}' as u32, 0); }
                "::" => {
                    ex.toks.push(kind::PUNCT, F_JOINT, sp0, sp1, b':' as u32, 0);
                    ex.toks.push(kind::PUNCT, 0, sp0, sp1, b':' as u32, 0);
                }
                s if s.len() == 1 && !s.as_bytes()[0].is_ascii_alphanumeric() && s != "_" => {
                    ex.toks.push(kind::PUNCT, 0, sp0, sp1, s.as_bytes()[0] as u32, 0);
                }
                name => {
                    let s = ex.syms.intern(&mut ex.src, name.as_bytes());
                    ex.toks.push(kind::IDENT, 0, sp0, sp1, s, ctx);
                }
            }
        }
    };

    emit_s(ex, &["{"]);
    if let Some(asm_idx) = asm_idx {
        emit_s(ex, &["let", "__concorde_asm_id", ":", "usize", "="]);
        let (ilo, ihi) = ex.src.add(asm_idx.to_string().as_bytes());
        ex.toks.push(kind::LIT_INT, 0, ilo, ihi, NO_SYM, 0);
        emit_s(ex, &[";"]);
    }
    if asm_idx.is_some() || !in_exprs.is_empty() {
        emit_s(ex, &["let", "_", "=", "("]);
        for &(a, b) in in_exprs {
            emit_s(ex, &["&", "("]);
            ex.toks.copy_range(a, b);
            emit_s(ex, &[")", ","]);
        }
        emit_s(ex, &[")", ";"]);
    }
    for &(a, b) in out_exprs {
        ex.toks.copy_range(a, b);
        emit_s(
            ex,
            &["=", "unsafe", "{", "::", "core", "::", "mem", "::", "MaybeUninit", "::", "uninit", "(", ")", ".", "assume_init", "(", ")", "}", ";"],
        );
    }
    if emit_never {
        emit_s(ex, &["loop", "{", "}"]);
    }
    emit_s(ex, &["}"]);
}

/// Lowers x86_64 unsigned wide division (`div {0:e}` / `div {0:r}` / `div {0:w}` / `div {0}` with `ax`/`dx`
/// operands, e.g. `num-bigint::biguint::division::div_wide`) directly to exact wide Rust division instead of
/// uninitialized outputs.
fn try_emit_x86_div(
    ex: &mut Expander,
    call: &Call,
    stripped: &str,
    ops: &[ParsedOp],
    regs: &[Option<String>],
    outs: &[Option<(usize, usize)>],
) -> bool {
    if ops.len() != 3 || regs.len() != 3 || outs.len() != 3 {
        return false;
    }
    let line = stripped.trim().trim_end_matches(';').trim();
    if line.contains('\n') || line.contains(';') {
        return false;
    }
    let mut parts = line.split_whitespace();
    let Some(mnem) = parts.next() else { return false };
    let Some(arg) = parts.next() else { return false };
    if parts.next().is_some() || !matches!(mnem, "div" | "divw" | "divl" | "divq") {
        return false;
    }
    let inner = match arg.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
        Some(s) => s,
        None => return false,
    };
    let (op_ref, modifier) = match inner.split_once(':') {
        Some((r, m)) => (r, Some(m)),
        None => (inner, None),
    };
    let div_idx = if op_ref.is_empty() {
        0
    } else if let Ok(i) = op_ref.parse::<usize>() {
        i
    } else if let Some(i) = ops.iter().position(|o| o.name.as_deref() == Some(op_ref)) {
        i
    } else {
        return false;
    };
    if div_idx >= ops.len() {
        return false;
    }
    let Some(div_in) = ops[div_idx].in_expr else { return false };
    let mut ax_idx = None;
    let mut dx_idx = None;
    for (i, r) in regs.iter().enumerate() {
        if i == div_idx {
            continue;
        }
        match r.as_deref() {
            Some("ax" | "eax" | "rax") => ax_idx = Some(i),
            Some("dx" | "edx" | "rdx") => dx_idx = Some(i),
            _ => return false,
        }
    }
    let (Some(ax_i), Some(dx_i)) = (ax_idx, dx_idx) else { return false };
    let (Some(ax_in), Some(dx_in)) = (ops[ax_i].in_expr, ops[dx_i].in_expr) else { return false };
    let (narrow, wide, shift): (&str, &str, &str) = match (modifier, mnem) {
        (Some("w"), _) | (None, "divw") => ("u16", "u32", "16"),
        (Some("e"), _) | (None, "divl") => ("u32", "u64", "32"),
        (Some("r"), _) | (None, "divq") => ("u64", "u128", "64"),
        (None, "div") => match regs[ax_i].as_deref() {
            Some("eax") => ("u32", "u64", "32"),
            _ => ("u64", "u128", "64"),
        },
        _ => return false,
    };

    let t = call.path_tok as usize;
    let (sp0, sp1, ctx) = (ex.toks.lo[t], ex.toks.hi[t], ex.toks.ctx[t]);
    let emit_s = |ex: &mut Expander, toks: &[&str]| {
        for &tok in toks {
            match tok {
                "(" => { ex.toks.push(kind::OPEN_PAREN, 0, sp0, sp1, b'(' as u32, 0); }
                ")" => { ex.toks.push(kind::CLOSE_PAREN, 0, sp0, sp1, b')' as u32, 0); }
                "{" => { ex.toks.push(kind::OPEN_BRACE, 0, sp0, sp1, b'{' as u32, 0); }
                "}" => { ex.toks.push(kind::CLOSE_BRACE, 0, sp0, sp1, b'}' as u32, 0); }
                "<<" => {
                    ex.toks.push(kind::PUNCT, F_JOINT, sp0, sp1, b'<' as u32, 0);
                    ex.toks.push(kind::PUNCT, 0, sp0, sp1, b'<' as u32, 0);
                }
                s if s.bytes().all(|b| b.is_ascii_digit()) => {
                    let (ilo, ihi) = ex.src.add(s.as_bytes());
                    ex.toks.push(kind::LIT_INT, 0, ilo, ihi, NO_SYM, 0);
                }
                s if s.len() == 1 && !s.as_bytes()[0].is_ascii_alphanumeric() && s != "_" => {
                    ex.toks.push(kind::PUNCT, 0, sp0, sp1, s.as_bytes()[0] as u32, 0);
                }
                name => {
                    let s = ex.syms.intern(&mut ex.src, name.as_bytes());
                    ex.toks.push(kind::IDENT, 0, sp0, sp1, s, ctx);
                }
            }
        }
    };

    emit_s(ex, &["{", "let", "__concorde_div_d", ":", wide, "=", "("]);
    ex.toks.copy_range(div_in.0, div_in.1);
    emit_s(ex, &[")", "as", narrow, "as", wide, ";", "let", "__concorde_div_n", ":", wide, "=", "(", "(", "("]);
    ex.toks.copy_range(dx_in.0, dx_in.1);
    emit_s(ex, &[")", "as", narrow, "as", wide, ")", "<<", shift, ")", "|", "(", "("]);
    ex.toks.copy_range(ax_in.0, ax_in.1);
    emit_s(
        ex,
        &[
            ")", "as", narrow, "as", wide, ")", ";",
            "let", "__concorde_div_q", ":", narrow, "=", "(", "__concorde_div_n", "/", "__concorde_div_d", ")", "as", narrow, ";",
            "let", "__concorde_div_r", ":", narrow, "=", "(", "__concorde_div_n", "%", "__concorde_div_d", ")", "as", narrow, ";",
        ],
    );
    if let Some((a, b)) = outs[ax_i] {
        ex.toks.copy_range(a, b);
        emit_s(ex, &["=", "__concorde_div_q", ";"]);
    } else {
        emit_s(ex, &["let", "_", "=", "__concorde_div_q", ";"]);
    }
    if let Some((a, b)) = outs[dx_i] {
        ex.toks.copy_range(a, b);
        emit_s(ex, &["=", "__concorde_div_r", ";"]);
    } else {
        emit_s(ex, &["let", "_", "=", "__concorde_div_r", ";"]);
    }
    emit_s(ex, &["}"]);
    true
}

/// Whether an x86_64 register spec names a 128-bit XMM register or class (`xmm_reg`, `xmm0`..`xmm15`).
fn is_x86_xmm_spec(spec: Option<&str>) -> bool {
    let Some(s) = spec else { return false };
    if s == "xmm_reg" {
        return true;
    }
    s.strip_prefix("xmm").is_some_and(|n| n.parse::<u8>().is_ok_and(|k| k < 16))
}

/// Lowers x86_64 SSE/FMA/AVX `asm!` (`sqrtss`, `sqrtsd`, `vfmadd*`, and 128-bit `xmm_reg` bitwise/compare/movemask
/// ops `pcmpeqb`/`pcmpeqw`/`pcmpeqd`/`pand`/`pandn`/`por`/`pxor`/`pmovmskb` + `v*` VEX forms, e.g. `libm` &
/// `constant_time_eq`) directly to `#![no_std]`-safe `::core::arch::x86_64` intrinsics instead of leaving outputs
/// uninitialized.
fn try_emit_x86_sse_math(
    ex: &mut Expander,
    call: &Call,
    stripped: &str,
    ops: &[ParsedOp],
    x86_regs: &[Option<String>],
    outs: &[Option<(usize, usize)>],
    att_syntax: bool,
) -> bool {
    let line = stripped.trim().trim_end_matches(';').trim();
    if line.is_empty() || line.contains('\n') || line.contains(';') {
        return false;
    }
    let (mnem, rest) = match line.find(|c: char| c.is_ascii_whitespace()) {
        Some(p) => (&line[..p], line[p..].trim()),
        None => return false,
    };
    let args: Vec<&str> = rest.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
    let mut next_pos = 0usize;
    let mut resolve_op = |arg: &str| -> Option<usize> {
        let inner = arg.strip_prefix('{')?.strip_suffix('}')?;
        let op_ref = inner.split_once(':').map_or(inner, |(r, _)| r);
        let idx = if op_ref.is_empty() {
            let p = next_pos;
            next_pos += 1;
            p
        } else if let Ok(i) = op_ref.parse::<usize>() {
            i
        } else {
            ops.iter().position(|o| o.name.as_deref() == Some(op_ref))?
        };
        (idx < ops.len()).then_some(idx)
    };

    let t = call.path_tok as usize;
    let (sp0, sp1, ctx) = (ex.toks.lo[t], ex.toks.hi[t], ex.toks.ctx[t]);
    let emit_s = |ex: &mut Expander, toks: &[&str]| {
        for &tok in toks {
            match tok {
                "(" => { ex.toks.push(kind::OPEN_PAREN, 0, sp0, sp1, b'(' as u32, 0); }
                ")" => { ex.toks.push(kind::CLOSE_PAREN, 0, sp0, sp1, b')' as u32, 0); }
                "{" => { ex.toks.push(kind::OPEN_BRACE, 0, sp0, sp1, b'{' as u32, 0); }
                "}" => { ex.toks.push(kind::CLOSE_BRACE, 0, sp0, sp1, b'}' as u32, 0); }
                "::" => {
                    ex.toks.push(kind::PUNCT, F_JOINT, sp0, sp1, b':' as u32, 0);
                    ex.toks.push(kind::PUNCT, 0, sp0, sp1, b':' as u32, 0);
                }
                s if s.len() == 1 && !s.as_bytes()[0].is_ascii_alphanumeric() && s != "_" => {
                    ex.toks.push(kind::PUNCT, 0, sp0, sp1, s.as_bytes()[0] as u32, 0);
                }
                name => {
                    let s = ex.syms.intern(&mut ex.src, name.as_bytes());
                    ex.toks.push(kind::IDENT, 0, sp0, sp1, s, ctx);
                }
            }
        }
    };

    match (mnem, args.as_slice()) {
        ("sqrtss" | "sqrtsd", [a0, a1]) => {
            let (Some(i0), Some(i1)) = (resolve_op(a0), resolve_op(a1)) else { return false };
            let (di, si) = if att_syntax { (i1, i0) } else { (i0, i1) };
            let (Some(out_expr), Some(src_in)) = (outs.get(di).copied().flatten(), ops[si].in_expr) else {
                return false;
            };
            let is_f64 = mnem == "sqrtsd";
            emit_s(ex, &["{", "let", "__concorde_sse_src", ":", if is_f64 { "f64" } else { "f32" }, "=", "("]);
            ex.toks.copy_range(src_in.0, src_in.1);
            emit_s(ex, &[")", ";"]);
            ex.toks.copy_range(out_expr.0, out_expr.1);
            if is_f64 {
                emit_s(
                    ex,
                    &[
                        "=", "::", "core", "::", "arch", "::", "x86_64", "::", "_mm_cvtsd_f64", "(",
                        "::", "core", "::", "arch", "::", "x86_64", "::", "_mm_sqrt_sd", "(",
                        "::", "core", "::", "arch", "::", "x86_64", "::", "_mm_setzero_pd", "(", ")", ",",
                        "::", "core", "::", "arch", "::", "x86_64", "::", "_mm_set_sd", "(", "__concorde_sse_src", ")",
                        ")", ")", ";", "}",
                    ],
                );
            } else {
                emit_s(
                    ex,
                    &[
                        "=", "::", "core", "::", "arch", "::", "x86_64", "::", "_mm_cvtss_f32", "(",
                        "::", "core", "::", "arch", "::", "x86_64", "::", "_mm_sqrt_ss", "(",
                        "::", "core", "::", "arch", "::", "x86_64", "::", "_mm_set_ss", "(", "__concorde_sse_src", ")",
                        ")", ")", ";", "}",
                    ],
                );
            }
            true
        }
        (
            "pcmpeqb" | "pcmpeqw" | "pcmpeqd" | "pand" | "pandn" | "por" | "pxor",
            [a0, a1],
        ) => {
            let (Some(i0), Some(i1)) = (resolve_op(a0), resolve_op(a1)) else { return false };
            let (di, si) = if att_syntax { (i1, i0) } else { (i0, i1) };
            let reg_of = |idx: usize| x86_regs.get(idx).and_then(|r| r.as_deref());
            if !is_x86_xmm_spec(reg_of(di)) || !is_x86_xmm_spec(reg_of(si)) {
                return false;
            }
            let Some(out_expr) = outs.get(di).copied().flatten() else { return false };
            if mnem == "pxor" && di == si && ops[di].in_expr.is_none() {
                emit_s(ex, &["{"]);
                ex.toks.copy_range(out_expr.0, out_expr.1);
                emit_s(
                    ex,
                    &["=", "::", "core", "::", "arch", "::", "x86_64", "::", "_mm_setzero_si128", "(", ")", ";", "}"],
                );
                return true;
            }
            let (Some(a_in), Some(b_in)) = (ops[di].in_expr, ops[si].in_expr) else { return false };
            let intr = match mnem {
                "pcmpeqb" => "_mm_cmpeq_epi8",
                "pcmpeqw" => "_mm_cmpeq_epi16",
                "pcmpeqd" => "_mm_cmpeq_epi32",
                "pand" => "_mm_and_si128",
                "pandn" => "_mm_andnot_si128",
                "por" => "_mm_or_si128",
                "pxor" => "_mm_xor_si128",
                _ => return false,
            };
            emit_s(ex, &["{", "let", "__concorde_sse_a", "=", "("]);
            ex.toks.copy_range(a_in.0, a_in.1);
            emit_s(ex, &[")", ";", "let", "__concorde_sse_b", "=", "("]);
            ex.toks.copy_range(b_in.0, b_in.1);
            emit_s(ex, &[")", ";"]);
            ex.toks.copy_range(out_expr.0, out_expr.1);
            emit_s(
                ex,
                &[
                    "=", "::", "core", "::", "arch", "::", "x86_64", "::", intr, "(",
                    "__concorde_sse_a", ",", "__concorde_sse_b", ")", ";", "}",
                ],
            );
            true
        }
        (
            "vpcmpeqb" | "vpcmpeqw" | "vpcmpeqd" | "vpand" | "vpandn" | "vpor" | "vpxor",
            [a0, a1, a2],
        ) => {
            let (Some(i0), Some(i1), Some(i2)) = (resolve_op(a0), resolve_op(a1), resolve_op(a2)) else {
                return false;
            };
            let (di, si1, si2) = if att_syntax { (i2, i1, i0) } else { (i0, i1, i2) };
            let reg_of = |idx: usize| x86_regs.get(idx).and_then(|r| r.as_deref());
            if !is_x86_xmm_spec(reg_of(di)) || !is_x86_xmm_spec(reg_of(si1)) || !is_x86_xmm_spec(reg_of(si2)) {
                return false;
            }
            let Some(out_expr) = outs.get(di).copied().flatten() else { return false };
            if mnem == "vpxor" && si1 == si2 && ops[si1].in_expr.is_none() {
                emit_s(ex, &["{"]);
                ex.toks.copy_range(out_expr.0, out_expr.1);
                emit_s(
                    ex,
                    &["=", "::", "core", "::", "arch", "::", "x86_64", "::", "_mm_setzero_si128", "(", ")", ";", "}"],
                );
                return true;
            }
            let (Some(a_in), Some(b_in)) = (ops[si1].in_expr, ops[si2].in_expr) else { return false };
            let intr = match mnem {
                "vpcmpeqb" => "_mm_cmpeq_epi8",
                "vpcmpeqw" => "_mm_cmpeq_epi16",
                "vpcmpeqd" => "_mm_cmpeq_epi32",
                "vpand" => "_mm_and_si128",
                "vpandn" => "_mm_andnot_si128",
                "vpor" => "_mm_or_si128",
                "vpxor" => "_mm_xor_si128",
                _ => return false,
            };
            emit_s(ex, &["{", "let", "__concorde_sse_a", "=", "("]);
            ex.toks.copy_range(a_in.0, a_in.1);
            emit_s(ex, &[")", ";", "let", "__concorde_sse_b", "=", "("]);
            ex.toks.copy_range(b_in.0, b_in.1);
            emit_s(ex, &[")", ";"]);
            ex.toks.copy_range(out_expr.0, out_expr.1);
            emit_s(
                ex,
                &[
                    "=", "::", "core", "::", "arch", "::", "x86_64", "::", intr, "(",
                    "__concorde_sse_a", ",", "__concorde_sse_b", ")", ";", "}",
                ],
            );
            true
        }
        ("pmovmskb" | "vpmovmskb", [a0, a1]) => {
            let (Some(i0), Some(i1)) = (resolve_op(a0), resolve_op(a1)) else { return false };
            let (di, si) = if att_syntax { (i1, i0) } else { (i0, i1) };
            let reg_of = |idx: usize| x86_regs.get(idx).and_then(|r| r.as_deref());
            if !is_x86_xmm_spec(reg_of(si)) || is_x86_xmm_spec(reg_of(di)) {
                return false;
            }
            let (Some(out_expr), Some(src_in)) = (outs.get(di).copied().flatten(), ops[si].in_expr) else {
                return false;
            };
            emit_s(ex, &["{", "let", "__concorde_sse_src", "=", "("]);
            ex.toks.copy_range(src_in.0, src_in.1);
            emit_s(ex, &[")", ";"]);
            ex.toks.copy_range(out_expr.0, out_expr.1);
            emit_s(
                ex,
                &[
                    "=", "(", "::", "core", "::", "arch", "::", "x86_64", "::", "_mm_movemask_epi8", "(",
                    "__concorde_sse_src", ")", "as", "u32", ")", "as", "_", ";", "}",
                ],
            );
            true
        }
        (
            "vfmadd213ss" | "vfmadd213sd" | "vfmadd132ss" | "vfmadd132sd" | "vfmadd231ss" | "vfmadd231sd",
            [o0, o1, o2],
        ) => {
            let (Some(i0), Some(i1), Some(i2)) = (resolve_op(o0), resolve_op(o1), resolve_op(o2)) else {
                return false;
            };
            let (ai, bi, ci) = if mnem.starts_with("vfmadd213") {
                (i0, i1, i2)
            } else if mnem.starts_with("vfmadd132") {
                (i0, i2, i1)
            } else {
                (i1, i2, i0)
            };
            let (Some(out_expr), Some(a_in), Some(b_in), Some(c_in)) =
                (outs.get(i0).copied().flatten(), ops[ai].in_expr, ops[bi].in_expr, ops[ci].in_expr)
            else {
                return false;
            };
            let ty = if mnem.ends_with("sd") { "f64" } else { "f32" };
            emit_s(ex, &["{", "let", "__concorde_fma_a", ":", ty, "=", "("]);
            ex.toks.copy_range(a_in.0, a_in.1);
            emit_s(ex, &[")", ";", "let", "__concorde_fma_b", ":", ty, "=", "("]);
            ex.toks.copy_range(b_in.0, b_in.1);
            emit_s(ex, &[")", ";", "let", "__concorde_fma_c", ":", ty, "=", "("]);
            ex.toks.copy_range(c_in.0, c_in.1);
            emit_s(ex, &[")", ";"]);
            ex.toks.copy_range(out_expr.0, out_expr.1);
            emit_s(ex, &["=", "__concorde_fma_a", "*", "__concorde_fma_b", "+", "__concorde_fma_c", ";", "}"]);
            true
        }
        ("vfmaddss" | "vfmaddsd", [dst_a, a_a, b_a, c_a]) => {
            let (Some(di), Some(ai), Some(bi), Some(ci)) =
                (resolve_op(dst_a), resolve_op(a_a), resolve_op(b_a), resolve_op(c_a))
            else {
                return false;
            };
            let (Some(out_expr), Some(a_in), Some(b_in), Some(c_in)) =
                (outs.get(di).copied().flatten(), ops[ai].in_expr, ops[bi].in_expr, ops[ci].in_expr)
            else {
                return false;
            };
            let ty = if mnem.ends_with("sd") { "f64" } else { "f32" };
            emit_s(ex, &["{", "let", "__concorde_fma_a", ":", ty, "=", "("]);
            ex.toks.copy_range(a_in.0, a_in.1);
            emit_s(ex, &[")", ";", "let", "__concorde_fma_b", ":", ty, "=", "("]);
            ex.toks.copy_range(b_in.0, b_in.1);
            emit_s(ex, &[")", ";", "let", "__concorde_fma_c", ":", ty, "=", "("]);
            ex.toks.copy_range(c_in.0, c_in.1);
            emit_s(ex, &[")", ";"]);
            ex.toks.copy_range(out_expr.0, out_expr.1);
            emit_s(ex, &["=", "__concorde_fma_a", "*", "__concorde_fma_b", "+", "__concorde_fma_c", ";", "}"]);
            true
        }
        _ => false,
    }
}
