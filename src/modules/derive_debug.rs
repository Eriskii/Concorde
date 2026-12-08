//! `#[derive(Debug)]` inherent `__eris_fmt_debug(&self, __eris_dbg_out: &mut String)` impl synthesis.

use super::derive::{parse_tuple_fields, scan_field_ty_end, skip_field_attrs_and_pub};
use super::pretok::{PreTok, PreTokKind, lex_pre_tokens, render_tokens};

fn emit_debug_field_call(
    expr_str: &str,
    fty: &[PreTok],
    is_ref_binding: bool,
    step_idx: usize,
    out: &mut Vec<PreTok>,
) -> bool {
    let fty_str = render_tokens(fty);
    let starts_with_ref = fty.first().is_some_and(|t| t.is_punct("&"));
    let code = if starts_with_ref {
        if is_ref_binding {
            format!(
                "let __dd_v_{k}: {ty} = *{e}; __eris_fmt_spec(__eris_dbg_out, __dd_v_{k}, \"?\");",
                k = step_idx,
                ty = fty_str,
                e = expr_str
            )
        } else {
            format!(
                "let __dd_v_{k}: {ty} = {e}; __eris_fmt_spec(__eris_dbg_out, __dd_v_{k}, \"?\");",
                k = step_idx,
                ty = fty_str,
                e = expr_str
            )
        }
    } else if is_ref_binding {
        format!(
            "let __dd_v_{k}: &{ty} = {e}; __eris_fmt_spec(__eris_dbg_out, __dd_v_{k}, \"?\");",
            k = step_idx,
            ty = fty_str,
            e = expr_str
        )
    } else {
        format!(
            "let __dd_v_{k}: &{ty} = &{e}; __eris_fmt_spec(__eris_dbg_out, __dd_v_{k}, \"?\");",
            k = step_idx,
            ty = fty_str,
            e = expr_str
        )
    };
    let Ok(toks) = lex_pre_tokens(&code) else {
        return false;
    };
    out.extend(toks);
    true
}

pub(super) fn emit_unit_struct_debug_impl(sname: &str, out: &mut Vec<PreTok>) {
    let code = format!(
        "impl {s} {{ pub fn __eris_fmt_debug(&self, __eris_dbg_out: &mut String) {{ __eris_dbg_out.push_str(\"{s}\"); }} }}",
        s = sname
    );
    if let Ok(toks) = lex_pre_tokens(&code) {
        out.extend(toks);
    }
}

pub(super) fn emit_named_struct_debug_impl(sname: &str, fields: &[(String, Vec<PreTok>)], out: &mut Vec<PreTok>) {
    if fields.is_empty() {
        emit_unit_struct_debug_impl(sname, out);
        return;
    }
    let mut body = Vec::new();
    let Ok(open) = lex_pre_tokens(&format!("__eris_dbg_out.push_str(\"{} {{ \");", sname)) else {
        return;
    };
    body.extend(open);
    for (idx, (fname, fty)) in fields.iter().enumerate() {
        let sep = if idx == 0 { format!("{}: ", fname) } else { format!(", {}: ", fname) };
        let Ok(label) = lex_pre_tokens(&format!("__eris_dbg_out.push_str(\"{}\");", sep)) else {
            return;
        };
        body.extend(label);
        if !emit_debug_field_call(&format!("self.{}", fname), fty, false, idx, &mut body) {
            return;
        }
    }
    let close_str = if fields.is_empty() { "}" } else { " }" };
    let Ok(close) = lex_pre_tokens(&format!("__eris_dbg_out.push_str(\"{}\");", close_str)) else {
        return;
    };
    body.extend(close);
    let Ok(hdr) =
        lex_pre_tokens(&format!("impl {} {{ pub fn __eris_fmt_debug(&self, __eris_dbg_out: &mut String) {{", sname))
    else {
        return;
    };
    let Ok(tl) = lex_pre_tokens("} }") else {
        return;
    };
    out.extend(hdr);
    out.extend(body);
    out.extend(tl);
}

pub(super) fn emit_tuple_struct_debug_impl(sname: &str, elems_ty: &[Vec<PreTok>], out: &mut Vec<PreTok>) {
    let mut body = Vec::new();
    let Ok(open) = lex_pre_tokens(&format!("__eris_dbg_out.push_str(\"{}(\");", sname)) else {
        return;
    };
    body.extend(open);
    for (idx, fty) in elems_ty.iter().enumerate() {
        if idx > 0 {
            let Ok(comma) = lex_pre_tokens("__eris_dbg_out.push_str(\", \");") else {
                return;
            };
            body.extend(comma);
        }
        if !emit_debug_field_call(&format!("self.{}", idx), fty, false, idx, &mut body) {
            return;
        }
    }
    let Ok(close) = lex_pre_tokens("__eris_dbg_out.push_str(\")\");") else {
        return;
    };
    body.extend(close);
    let Ok(hdr) =
        lex_pre_tokens(&format!("impl {} {{ pub fn __eris_fmt_debug(&self, __eris_dbg_out: &mut String) {{", sname))
    else {
        return;
    };
    let Ok(tl) = lex_pre_tokens("} }") else {
        return;
    };
    out.extend(hdr);
    out.extend(body);
    out.extend(tl);
}

pub(super) fn emit_enum_debug_impl(ename: &str, body_toks: &[PreTok], out: &mut Vec<PreTok>) {
    let mut variants: Vec<(String, Vec<Vec<PreTok>>)> = Vec::new();
    let mut p = 0usize;
    while p < body_toks.len() {
        p = skip_field_attrs_and_pub(body_toks, p);
        if p >= body_toks.len() {
            break;
        }
        if body_toks[p].kind != PreTokKind::Ident {
            return;
        }
        let vname = body_toks[p].text.clone();
        p += 1;
        let mut payload = Vec::new();
        if p < body_toks.len() && body_toks[p].kind == PreTokKind::LParen {
            let start = p + 1;
            let mut d = 1usize;
            p += 1;
            while p < body_toks.len() && d > 0 {
                if body_toks[p].kind == PreTokKind::LParen {
                    d += 1;
                } else if body_toks[p].kind == PreTokKind::RParen {
                    d -= 1;
                }
                p += 1;
            }
            payload = parse_tuple_fields(&body_toks[start..p.saturating_sub(1)]);
        } else if p < body_toks.len() && body_toks[p].kind == PreTokKind::LBrace {
            return;
        } else if p < body_toks.len() && body_toks[p].is_punct("=") {
            p = scan_field_ty_end(body_toks, p + 1);
        }
        variants.push((vname, payload));
        if p < body_toks.len() && body_toks[p].is_punct(",") {
            p += 1;
        }
    }
    if variants.is_empty() {
        return;
    }

    let mut body = Vec::new();
    let Ok(mhdr) = lex_pre_tokens("match self {") else {
        return;
    };
    body.extend(mhdr);
    for (vidx, (vname, fields)) in variants.iter().enumerate() {
        if fields.is_empty() {
            let Ok(arm) =
                lex_pre_tokens(&format!("{}::{} => {{ __eris_dbg_out.push_str(\"{}\"); }},", ename, vname, vname))
            else {
                return;
            };
            body.extend(arm);
            continue;
        }
        let binds: Vec<String> = (0..fields.len()).map(|k| format!("__dd_p_{}_{}", vidx, k)).collect();
        let Ok(arm_open) = lex_pre_tokens(&format!(
            "{}::{}({}) => {{ __eris_dbg_out.push_str(\"{}(\");",
            ename,
            vname,
            binds.join(", "),
            vname
        )) else {
            return;
        };
        body.extend(arm_open);
        for (k, fty) in fields.iter().enumerate() {
            if k > 0 {
                let Ok(comma) = lex_pre_tokens("__eris_dbg_out.push_str(\", \");") else {
                    return;
                };
                body.extend(comma);
            }
            if !emit_debug_field_call(&binds[k], fty, false, vidx * 32 + k, &mut body) {
                return;
            }
        }
        let Ok(arm_close) = lex_pre_tokens("__eris_dbg_out.push_str(\")\"); },") else {
            return;
        };
        body.extend(arm_close);
    }
    let Ok(mtl) = lex_pre_tokens("}") else {
        return;
    };
    body.extend(mtl);

    let Ok(hdr) =
        lex_pre_tokens(&format!("impl {} {{ pub fn __eris_fmt_debug(&self, __eris_dbg_out: &mut String) {{", ename))
    else {
        return;
    };
    let Ok(tl) = lex_pre_tokens("} }") else {
        return;
    };
    out.extend(hdr);
    out.extend(body);
    out.extend(tl);
}
