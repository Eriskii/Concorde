//! `#[derive(PartialOrd, Ord)]` inherent `cmp(&self, other: &Self) -> Ordering` and
//! `partial_cmp(&self, other: &Self) -> Option<Ordering>` impl synthesis.

use super::derive::{extract_named_generic_args, parse_tuple_fields, scan_field_ty_end, skip_field_attrs_and_pub};
use super::pretok::{PreTok, PreTokKind, lex_pre_tokens};

fn is_float_ty(ty_toks: &[PreTok]) -> bool {
    ty_toks.len() == 1 && (ty_toks[0].is_ident("f64") || ty_toks[0].is_ident("f32"))
}

fn is_builtin_ord_ty(ty_toks: &[PreTok]) -> bool {
    if ty_toks.is_empty() {
        return true;
    }
    if ty_toks.len() == 1 && ty_toks[0].kind == PreTokKind::Ident {
        return matches!(
            ty_toks[0].text.as_str(),
            "i64" | "i32" | "isize" | "u64" | "u32" | "usize" | "u8" | "bool" | "char" | "String" | "Ordering"
        );
    }
    if ty_toks[0].is_punct("&") || ty_toks[0].kind == PreTokKind::LParen || ty_toks[0].kind == PreTokKind::LBracket {
        return true;
    }
    extract_named_generic_args(ty_toks, "Vec").is_some()
}

fn user_type_ident(ty_toks: &[PreTok]) -> Option<&str> {
    if ty_toks.len() == 1 && ty_toks[0].kind == PreTokKind::Ident {
        let s = ty_toks[0].text.as_str();
        if s.chars().next().is_some_and(|c| c.is_ascii_uppercase())
            && !matches!(
                s,
                "String"
                    | "Vec"
                    | "Option"
                    | "Result"
                    | "Ordering"
                    | "Box"
                    | "HashMap"
                    | "HashSet"
                    | "BTreeMap"
                    | "BTreeSet"
                    | "VecDeque"
                    | "BinaryHeap"
            )
        {
            return Some(s);
        }
    }
    None
}

/// Emit a single field comparison step inside `cmp` (`is_partial == false`) or `partial_cmp` (`is_partial == true`).
/// When `is_ref` is true, `a_expr` and `b_expr` are already `&FieldTy` (e.g. from `match self` or `match &opt`).
fn emit_field_cmp_step(
    a_expr: &str,
    b_expr: &str,
    fty: &[PreTok],
    is_partial: bool,
    is_ref: bool,
    step_idx: usize,
    out: &mut Vec<PreTok>,
) -> bool {
    let amp = if is_ref { "" } else { "&" };
    if let Some(opt_args) = extract_named_generic_args(fty, "Option")
        && opt_args.len() == 1
    {
        let inner = opt_args[0];
        let mut inner_body = Vec::new();
        let oa = format!("__do_oa_{}", step_idx);
        let ob = format!("__do_ob_{}", step_idx);
        if !emit_field_cmp_step(&oa, &ob, inner, is_partial, true, step_idx + 100, &mut inner_body) {
            return false;
        }
        let less = if is_partial { "Some(Ordering::Less)" } else { "Ordering::Less" };
        let greater = if is_partial { "Some(Ordering::Greater)" } else { "Ordering::Greater" };
        let Ok(head) = lex_pre_tokens(&format!(
            "match {amp}{a} {{ None => {{ match {amp}{b} {{ None => {{}}, Some(_) => return {less}, }} }}, Some({oa}) => {{ match {amp}{b} {{ None => return {greater}, Some({ob}) => {{",
            amp = amp,
            a = a_expr,
            b = b_expr,
            less = less,
            oa = oa,
            greater = greater,
            ob = ob
        )) else {
            return false;
        };
        let Ok(tail) = lex_pre_tokens("} } } }") else {
            return false;
        };
        out.extend(head);
        out.extend(inner_body);
        out.extend(tail);
        return true;
    }

    if is_float_ty(fty) {
        if !is_partial {
            return false; // `f64` does not implement `Ord`
        }
        let deref = if is_ref { "*" } else { "" };
        let Ok(toks) = lex_pre_tokens(&format!(
            "if {d}{a} < {d}{b} {{ return Some(Ordering::Less); }} if {d}{a} > {d}{b} {{ return Some(Ordering::Greater); }} if {d}{a} != {d}{b} {{ return None; }}",
            d = deref,
            a = a_expr,
            b = b_expr
        )) else {
            return false;
        };
        out.extend(toks);
        return true;
    }

    if let Some(ut) = user_type_ident(fty) {
        let code = if is_partial {
            format!(
                "match {ut}::partial_cmp({amp}{a}, {amp}{b}) {{ Some(Ordering::Equal) => {{}}, Some(__do_p_{k}) => return Some(__do_p_{k}), None => return None, }}",
                k = step_idx,
                ut = ut,
                amp = amp,
                a = a_expr,
                b = b_expr
            )
        } else {
            format!(
                "let __do_c_{k} = {ut}::cmp({amp}{a}, {amp}{b}); if !__do_c_{k}.is_eq() {{ return __do_c_{k}; }}",
                k = step_idx,
                ut = ut,
                amp = amp,
                a = a_expr,
                b = b_expr
            )
        };
        let Ok(toks) = lex_pre_tokens(&code) else {
            return false;
        };
        out.extend(toks);
        return true;
    }

    if is_builtin_ord_ty(fty) {
        let less = if is_partial { "Some(Ordering::Less)" } else { "Ordering::Less" };
        let greater = if is_partial { "Some(Ordering::Greater)" } else { "Ordering::Greater" };
        let code = format!(
            "let __do_la_{k} = {amp}{a}; let __do_lb_{k} = {amp}{b}; if __do_la_{k} < __do_lb_{k} {{ return {less}; }} if __do_la_{k} > __do_lb_{k} {{ return {greater}; }}",
            k = step_idx,
            amp = amp,
            a = a_expr,
            b = b_expr,
            less = less,
            greater = greater
        );
        let Ok(toks) = lex_pre_tokens(&code) else {
            return false;
        };
        out.extend(toks);
        return true;
    }

    false
}

fn emit_ord_methods_from_pairs(
    tname: &str,
    pairs: &[(String, String, &[PreTok])],
    do_partial_ord: bool,
    do_ord: bool,
    out: &mut Vec<PreTok>,
) {
    let mut emitted_ord = false;
    if do_ord {
        let mut body = Vec::new();
        let mut ok = true;
        for (idx, (a_e, b_e, fty)) in pairs.iter().enumerate() {
            if !emit_field_cmp_step(a_e, b_e, fty, false, false, idx, &mut body) {
                ok = false;
                break;
            }
        }
        if ok
            && let Ok(hdr) =
                lex_pre_tokens(&format!("impl {} {{ pub fn cmp(&self, other: &Self) -> Ordering {{", tname))
            && let Ok(tl) = lex_pre_tokens("Ordering::Equal } }")
        {
            out.extend(hdr);
            out.extend(body);
            out.extend(tl);
            emitted_ord = true;
        }
    }
    if do_partial_ord {
        if emitted_ord {
            if let Ok(toks) = lex_pre_tokens(&format!(
                "impl {t} {{ pub fn partial_cmp(&self, other: &Self) -> Option<Ordering> {{ Some({t}::cmp(self, other)) }} }}",
                t = tname
            )) {
                out.extend(toks);
            }
        } else {
            let mut body = Vec::new();
            let mut ok = true;
            for (idx, (a_e, b_e, fty)) in pairs.iter().enumerate() {
                if !emit_field_cmp_step(a_e, b_e, fty, true, false, idx, &mut body) {
                    ok = false;
                    break;
                }
            }
            if ok
                && let Ok(hdr) = lex_pre_tokens(&format!(
                    "impl {} {{ pub fn partial_cmp(&self, other: &Self) -> Option<Ordering> {{",
                    tname
                ))
                && let Ok(tl) = lex_pre_tokens("Some(Ordering::Equal) } }")
            {
                out.extend(hdr);
                out.extend(body);
                out.extend(tl);
            }
        }
    }
}

pub(super) fn emit_struct_ord_impl(
    sname: &str,
    fields: &[(String, Vec<PreTok>)],
    do_partial_ord: bool,
    do_ord: bool,
    out: &mut Vec<PreTok>,
) {
    let pairs: Vec<(String, String, &[PreTok])> =
        fields.iter().map(|(fnm, fty)| (format!("self.{}", fnm), format!("other.{}", fnm), fty.as_slice())).collect();
    emit_ord_methods_from_pairs(sname, &pairs, do_partial_ord, do_ord, out);
}

pub(super) fn emit_tuple_struct_ord_impl(
    sname: &str,
    elems_ty: &[Vec<PreTok>],
    do_partial_ord: bool,
    do_ord: bool,
    out: &mut Vec<PreTok>,
) {
    let pairs: Vec<(String, String, &[PreTok])> = elems_ty
        .iter()
        .enumerate()
        .map(|(idx, fty)| (format!("self.{}", idx), format!("other.{}", idx), fty.as_slice()))
        .collect();
    emit_ord_methods_from_pairs(sname, &pairs, do_partial_ord, do_ord, out);
}

pub(super) fn emit_unit_struct_ord_impl(sname: &str, do_partial_ord: bool, do_ord: bool, out: &mut Vec<PreTok>) {
    emit_ord_methods_from_pairs(sname, &[], do_partial_ord, do_ord, out);
}

fn parse_signed_i64_lit(toks: &[PreTok]) -> Option<i64> {
    if toks.is_empty() {
        return None;
    }
    let (neg, t) = if toks.len() == 2 && toks[0].is_punct("-") && toks[1].kind == PreTokKind::Int {
        (true, &toks[1].text)
    } else if toks.len() == 1 && toks[0].kind == PreTokKind::Int {
        (false, &toks[0].text)
    } else {
        return None;
    };
    let raw = t.trim_end_matches(|c: char| c.is_ascii_alphabetic() || c == '_').replace('_', "");
    let val = if let Some(h) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        i64::from_str_radix(h, 16).ok()?
    } else if let Some(b) = raw.strip_prefix("0b").or_else(|| raw.strip_prefix("0B")) {
        i64::from_str_radix(b, 2).ok()?
    } else if let Some(o) = raw.strip_prefix("0o").or_else(|| raw.strip_prefix("0O")) {
        i64::from_str_radix(o, 8).ok()?
    } else {
        raw.parse::<i64>().ok()?
    };
    Some(if neg { -val } else { val })
}

pub(super) fn emit_enum_ord_impl(
    ename: &str,
    body: &[PreTok],
    do_partial_ord: bool,
    do_ord: bool,
    out: &mut Vec<PreTok>,
) {
    let mut variants: Vec<(String, Vec<Vec<PreTok>>, i64)> = Vec::new();
    let mut next_disc = 0i64;
    let mut p = 0usize;
    while p < body.len() {
        p = skip_field_attrs_and_pub(body, p);
        if p >= body.len() {
            break;
        }
        if body[p].kind != PreTokKind::Ident {
            return;
        }
        let vname = body[p].text.clone();
        p += 1;
        let mut payload = Vec::new();
        let mut disc = next_disc;
        if p < body.len() && body[p].kind == PreTokKind::LParen {
            let start = p + 1;
            let mut d = 1usize;
            p += 1;
            while p < body.len() && d > 0 {
                if body[p].kind == PreTokKind::LParen {
                    d += 1;
                } else if body[p].kind == PreTokKind::RParen {
                    d -= 1;
                }
                p += 1;
            }
            payload = parse_tuple_fields(&body[start..p.saturating_sub(1)]);
        } else if p < body.len() && body[p].kind == PreTokKind::LBrace {
            return; // named-field enum variants unsupported
        } else if p < body.len() && body[p].is_punct("=") {
            p += 1;
            let dstart = p;
            p = scan_field_ty_end(body, p);
            if let Some(v) = parse_signed_i64_lit(&body[dstart..p]) {
                disc = v;
            }
        }
        next_disc = disc.wrapping_add(1);
        variants.push((vname, payload, disc));
        if p < body.len() && body[p].is_punct(",") {
            p += 1;
        }
    }
    if variants.is_empty() {
        return;
    }

    let build_body = |is_partial: bool| -> Option<Vec<PreTok>> {
        let mut disc_arms = String::new();
        for (vname, fields, disc) in &variants {
            if fields.is_empty() {
                disc_arms.push_str(&format!("{}::{} => {}i64, ", ename, vname, disc));
            } else {
                let wilds = vec!["_"; fields.len()].join(", ");
                disc_arms.push_str(&format!("{}::{}({}) => {}i64, ", ename, vname, wilds, disc));
            }
        }
        let less = if is_partial { "Some(Ordering::Less)" } else { "Ordering::Less" };
        let greater = if is_partial { "Some(Ordering::Greater)" } else { "Ordering::Greater" };
        let eq = if is_partial { "Some(Ordering::Equal)" } else { "Ordering::Equal" };
        let mut body_toks = lex_pre_tokens(&format!(
            "let __do_da: i64 = match self {{ {arms} }}; let __do_db: i64 = match other {{ {arms} }}; if __do_da < __do_db {{ return {less}; }} if __do_da > __do_db {{ return {greater}; }}",
            arms = disc_arms,
            less = less,
            greater = greater
        ))
        .ok()?;

        let has_payload = variants.iter().any(|(_, f, _)| !f.is_empty());
        if has_payload {
            body_toks.extend(lex_pre_tokens("match self {").ok()?);
            for (vidx, (vname, fields, _)) in variants.iter().enumerate() {
                if fields.is_empty() {
                    body_toks.extend(lex_pre_tokens(&format!("{}::{} => {{}},", ename, vname)).ok()?);
                    continue;
                }
                let a_binds: Vec<String> = (0..fields.len()).map(|k| format!("__doa_{}_{}", vidx, k)).collect();
                let b_binds: Vec<String> = (0..fields.len()).map(|k| format!("__dob_{}_{}", vidx, k)).collect();
                body_toks.extend(
                    lex_pre_tokens(&format!(
                        "{}::{}({}) => {{ match other {{ {}::{}({}) => {{",
                        ename,
                        vname,
                        a_binds.join(", "),
                        ename,
                        vname,
                        b_binds.join(", ")
                    ))
                    .ok()?,
                );
                for (k, fty) in fields.iter().enumerate() {
                    if !emit_field_cmp_step(
                        &a_binds[k],
                        &b_binds[k],
                        fty,
                        is_partial,
                        true,
                        vidx * 32 + k,
                        &mut body_toks,
                    ) {
                        return None;
                    }
                }
                body_toks.extend(lex_pre_tokens("}, _ => {}, } },").ok()?);
            }
            body_toks.extend(lex_pre_tokens("}").ok()?);
        }
        body_toks.extend(lex_pre_tokens(eq).ok()?);
        Some(body_toks)
    };

    let mut emitted_ord = false;
    if do_ord
        && let Some(bt) = build_body(false)
        && let Ok(hdr) = lex_pre_tokens(&format!("impl {} {{ pub fn cmp(&self, other: &Self) -> Ordering {{", ename))
        && let Ok(tl) = lex_pre_tokens("} }")
    {
        out.extend(hdr);
        out.extend(bt);
        out.extend(tl);
        emitted_ord = true;
    }
    if do_partial_ord {
        if emitted_ord {
            if let Ok(toks) = lex_pre_tokens(&format!(
                "impl {e} {{ pub fn partial_cmp(&self, other: &Self) -> Option<Ordering> {{ Some({e}::cmp(self, other)) }} }}",
                e = ename
            )) {
                out.extend(toks);
            }
        } else if let Some(bt) = build_body(true)
            && let Ok(hdr) = lex_pre_tokens(&format!(
                "impl {} {{ pub fn partial_cmp(&self, other: &Self) -> Option<Ordering> {{",
                ename
            ))
            && let Ok(tl) = lex_pre_tokens("} }")
        {
            out.extend(hdr);
            out.extend(bt);
            out.extend(tl);
        }
    }
}
