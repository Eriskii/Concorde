//! Span rendering: `file:lo-hi` byte offsets into the original file, plus an expansion marker.

use std::rc::Rc;

use rustc_span::hygiene::{ExpnId, ExpnKind, MacroKind};
use rustc_span::{Span, SyntaxContext};

use super::ctx::Cx;

impl Cx<'_> {
    /// `file:lo-hi` (half-open byte range in the file as it is on disk), then `^eN` if the span comes from macro
    /// expansion N (`^desugar:for-loop` / `^ast-pass:std-imports` for compiler-made code), then `@l:c-l:c` with
    /// `--oracle-line-col`. Dummy spans print `<none>`.
    pub fn span(&self, sp: Span) -> String {
        if sp.is_dummy() {
            return "<none>".into();
        }
        let data = sp.data();
        let sm = self.tcx.sess.source_map();
        let sf = sm.lookup_source_file(data.lo);
        let name = self.file_name(&sf);
        let lo = sf.original_relative_byte_pos(data.lo).0;
        let hi = sf.original_relative_byte_pos(data.hi).0;
        let mut s = format!("{name}:{lo}-{hi}");
        s.push_str(&self.ctxt_marker(data.ctxt));
        if self.opts.line_col {
            let (a, b) = (sm.lookup_char_pos(data.lo), sm.lookup_char_pos(data.hi));
            s.push_str(&format!("@{}:{}-{}:{}", a.line, a.col.0 + 1, b.line, b.col.0 + 1));
        }
        s
    }

    /// The `^...` suffix for a syntax context, empty for the root context.
    pub fn ctxt_marker(&self, ctxt: SyntaxContext) -> String {
        if ctxt.is_root() { String::new() } else { format!("^{}", self.expn_label(ctxt.outer_expn())) }
    }

    /// Stable label of an expansion: `eN` for macro invocations (N = creation order, deterministic),
    /// kind names for compiler-made expansions (their ids depend on query order).
    pub fn expn_label(&self, id: ExpnId) -> String {
        if id == ExpnId::root() {
            return "e0".into();
        }
        match id.expn_data().kind {
            ExpnKind::Macro(..) | ExpnKind::Root => match id.as_local() {
                Some(l) => format!("e{}", l.as_u32()),
                None => format!("x{}.{}", id.krate.as_u32(), id.local_id.as_u32()),
            },
            ExpnKind::AstPass(p) => format!("ast-pass:{}", kebab(&format!("{p:?}"))),
            ExpnKind::Desugaring(d) => format!("desugar:{}", kebab(&format!("{d:?}"))),
        }
    }

    fn file_name(&self, sf: &rustc_span::SourceFile) -> Rc<str> {
        let key = sf.start_pos.0;
        if let Some(n) = self.files.borrow().get(&key) {
            return n.clone();
        }
        let mut n = sf.name.prefer_local_unconditionally().to_string();
        for p in &self.strip {
            if let Some(rest) = n.strip_prefix(p.as_str()) {
                n = rest.to_string();
                break;
            }
        }
        let n: Rc<str> = n.into();
        self.files.borrow_mut().insert(key, n.clone());
        n
    }
}

/// `MacroKind` as the dumps spell it.
pub fn macro_kind(k: MacroKind) -> &'static str {
    match k {
        MacroKind::Bang => "bang",
        MacroKind::Attr => "attr",
        MacroKind::Derive => "derive",
    }
}

/// `ForLoop` -> `for-loop`.
pub fn kebab(s: &str) -> String {
    let mut out = String::new();
    // Debug of a variant with fields (`FormatLiteral { source: true }`): keep the name only.
    let s = s.split(|c: char| !c.is_alphanumeric()).next().unwrap_or(s);
    for (i, c) in s.chars().enumerate() {
        if c.is_ascii_uppercase() {
            if i > 0 {
                out.push('-');
            }
            out.push(c.to_ascii_lowercase());
        } else {
            out.push(c);
        }
    }
    out
}
