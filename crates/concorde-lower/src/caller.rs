//! `#[track_caller]` and source locations (`LOWER.md`, "Panics").
//!
//! An instance of a `#[track_caller]` fn takes a hidden last argument, `&'static Location<'static>`. A call passes the
//! caller's own hidden argument when the caller tracks too, else a `Location` constant for the call site; inside a
//! tracking fn every location (checks, `Location::caller()`) is the incoming one, as in rustc. A site is rustc's
//! `caller_location_span`: the outermost macro call that made the node's first token (hygiene marks), else the node.
//! `Location` constants live in the data image; their file name pointer is a rebase fixup.

use crate::R;
use crate::cx::Cx;
use crate::fx::Fx;
use concorde_check::ast::{NONE, k};
use concorde_codegen::ir::{ModuleBuf, RelocTarget, Slot};
use concorde_codegen::opcodes::*;
use concorde_layout::data::FieldsShape;
use concorde_resolve::consts::dk;
use concorde_ty::consts::tk;

/// Where std's sources are (the loader's paths) and what rustc prints for them.
const RUST_SRC: &str = env!("CONCORDE_RUST_SRC");
const RUSTC_COMMIT: &str = env!("CONCORDE_RUSTC_COMMIT");

impl Cx<'_> {
    /// Whether instances of `def` take the hidden caller location: the attribute on the fn, or (inherited, as in
    /// rustc) on the trait method an impl method implements (`SliceIndex::index`).
    pub fn track_caller(&mut self, def: u32) -> bool {
        use crate::shared::ab;
        let v = self.sh.bits(def);
        if v & ab::TC_KNOWN != 0 {
            return v & ab::TC != 0;
        }
        let mut b = matches!(self.w.kind(def), dk::FN | dk::ASSOC_FN) && self.has_attr(def, "track_caller");
        if !b && self.w.kind(def) == dk::ASSOC_FN && self.w.kind(self.w.parent(def)) == dk::IMPL {
            if self.impl_trait.is_empty() {
                self.impl_trait = self.w.impls.iter().map(|r| (r.def, r.trait_def)).collect();
            }
            let tr = self.impl_trait.get(&self.w.parent(def)).copied();
            if let Some(m) = tr.filter(|&t| t != NONE).and_then(|t| self.w.assoc_like(t, def)) {
                b = self.has_attr(m, "track_caller");
            }
        }
        // An EII implementation takes the location its `#[track_caller]` declaration's callers pass.
        if !b && let Some(d) = self.eii_decl(def) {
            b = self.has_attr(d, "track_caller");
        }
        self.sh.set_bits(def, ab::TC_KNOWN | if b { ab::TC } else { 0 });
        b
    }

    /// `&'static core::panic::Location<'static>`.
    pub fn loc_ref_ty(&mut self) -> R<u32> {
        if let Some(t) = self.loc_ref {
            return Ok(t);
        }
        let d = self.def_at("core::panic::location::", "Location").ok_or("no core::panic::location::Location")?;
        let t = self.tcx().adt(d, &[]);
        let r = self.tcx().mk(tk::REF, t, 0);
        self.loc_ref = Some(r);
        Ok(r)
    }

    /// The byte offset a location for token `tok` names: the first token of the outermost macro call whose expansion
    /// made it (tokens a macro copied from its arguments keep their own place).
    pub fn site_byte(&self, tok: u32) -> u32 {
        let Some(p) = self.prov.as_ref() else { return NONE };
        let ex = p.ex;
        let mut tok = tok;
        let mut c = ex.toks.ctx.get(tok as usize).copied().unwrap_or(0);
        for _ in 0..256 {
            if c == 0 {
                break;
            }
            let Some(x) = ex.hyg.ctx.get(c as usize).and_then(|d| ex.hyg.expn.get(d.expn as usize)) else { break };
            tok = x.call_tok;
            c = x.call_ctx;
        }
        // A proc macro's output token whose text was made has its span's place (`Expander::site_of`).
        ex.toks.lo.get(tok as usize).map_or(NONE, |&lo| ex.site_of(lo))
    }

    /// `(file, line, column)` of a byte offset: the file's index in the corpus (`file_name` is what rustc prints for
    /// it), 1-based line, column in chars plus one.
    pub fn line_col(&mut self, byte: u32) -> Option<(u32, u32, u32)> {
        let p = self.prov.as_ref()?;
        let parsed = &p.refs.corpus.parsed;
        let base = &p.ex.src.base;
        let nf = parsed.paths.len().min(parsed.file_start.len());
        let f = parsed.file_start[..nf].partition_point(|&s| s <= byte).checked_sub(1)?;
        let lo = parsed.file_start[f] as usize;
        let hi = parsed.file_start.get(f + 1).map_or(base.len(), |&h| h as usize).min(base.len());
        if byte as usize >= hi {
            return None;
        }
        let make = || {
            let mut v = vec![lo as u32];
            crate::shared::newlines(&base[lo..hi], lo as u32 + 1, &mut v);
            v.into_boxed_slice()
        };
        let own;
        let lines: &[u32] = match self.sh.lines.get(f) {
            Some(l) => l.get_or_init(make),
            None => {
                own = make();
                &own
            }
        };
        let li = lines.partition_point(|&s| s <= byte) - 1;
        let start = lines[li] as usize;
        let col = std::str::from_utf8(&base[start..byte as usize]).map_or(byte as usize - start, |s| s.chars().count());
        Some((f as u32, li as u32 + 1, col as u32 + 1))
    }

    /// The name a `Location` gives file `f` of the corpus (`display_path`), made once per build (`shared.rs`).
    pub fn file_name(&self, f: u32) -> String {
        match self.sh.names.get(f as usize) {
            Some(n) => n.get_or_init(|| self.display_path(f as usize).into()).to_string(),
            None => self.display_path(f as usize),
        }
    }

    /// The path rustc puts in a `Location`: std's sources remapped to `/rustc/<commit>/`, the root file of the user
    /// crate or of a library compiled with it as it was named on its command line (that name's directory for the other
    /// files of the crate: the crate whose root's directory is the longest prefix of the path names it, as the
    /// expander's `display_path` for `file!`).
    fn display_path(&self, f: usize) -> String {
        let Some(prov) = self.prov.as_ref() else { return self.user_file.clone() };
        let p = prov.refs.corpus.parsed.paths[f].to_string_lossy().to_string();
        if let Some(rest) = p.strip_prefix(RUST_SRC) {
            return format!("/rustc/{RUSTC_COMMIT}/{rest}");
        }
        let mut best: Option<(usize, String)> = None;
        for l in self.libs.iter() {
            let (given, root) = (std::path::Path::new(&l.file), &l.root);
            if root.to_string_lossy() == p {
                return l.file.clone();
            }
            if let (Some(dir), Some(gdir)) = (root.parent(), given.parent())
                && let Ok(rel) = std::path::Path::new(&p).strip_prefix(dir)
                && best.as_ref().is_none_or(|b| dir.as_os_str().len() > b.0)
            {
                best = Some((dir.as_os_str().len(), gdir.join(rel).to_string_lossy().to_string()));
            }
        }
        best.map_or(p, |b| b.1)
    }

    /// The data offset of a `Location` constant (deduplicated) for `at` (`line_col`'s file, line and column; `None`:
    /// `<unknown>`, 0, 0); its `filename` is NUL-terminated in rodata.
    pub fn location_data(&mut self, m: &mut ModuleBuf, at: Option<(u32, u32, u32)>) -> R<u32> {
        let key = at.unwrap_or((u32::MAX, 0, 0));
        if let Some(&o) = self.locs.get(&key) {
            return Ok(o);
        }
        let (_, line, col) = key;
        let file = match at {
            Some((f, _, _)) => self.file_name(f),
            None => "<unknown>".to_string(),
        };
        if let Some(dl) = self.dirty_locs.as_deref() {
            if let Some(off) = dl
                .exact
                .get(&(file.clone(), line, col))
                .copied()
                .or_else(|| dl.by_file.get(&file).copied())
                .or(dl.any)
            {
                self.locs.insert(key, off);
                return Ok(off);
            }
        }
        let rt = self.loc_ref_ty()?;
        let lt = self.ent(rt)[1];
        let tl = self.tl(lt)?;
        let FieldsShape::Arbitrary { offsets, .. } = &tl.l.fields else { return Err("Location layout".into()) };
        // Fields in declaration order: `filename`, `line`, `col`, `_filename`.
        let (fo, lo, co) = (offsets[0] as usize, offsets[1] as usize, offsets[2] as usize);
        let mut bytes = vec![0u8; tl.size as usize];
        bytes[fo + 8..fo + 16].copy_from_slice(&(file.len() as u64).to_le_bytes());
        bytes[lo..lo + 4].copy_from_slice(&line.to_le_bytes());
        bytes[co..co + 4].copy_from_slice(&col.to_le_bytes());
        let mut text = file.as_bytes().to_vec();
        text.push(0);
        let s = self.rodata(m, &text);
        let off = m.add_data(&bytes, 8);
        self.log_item(off, bytes.len(), 8, crate::merge::ik::CONTENT | crate::merge::ik::IMMUT, 0);
        m.add_reloc(off + fo as u32, RelocTarget::Rodata(s), 0);
        self.locs.insert(key, off);
        Ok(off)
    }
}

impl Fx<'_, '_, '_> {
    /// Source byte offset of the current site (`self.site_tok` / `self.site` inside `self.tb`), captured eagerly so
    /// deferred cold blocks (e.g. `panic_block` inside an inlined callee) retain the exact callee location after
    /// `self.tb` is restored to the outer caller.
    pub fn current_site_byte(&self) -> u32 {
        let mut n = self.site;
        let body = &self.tb.body;
        // An expression in parentheses starts at the outermost one.
        while (n as usize) < body.len() {
            let p = body.parent[n as usize];
            if p == NONE || self.nk(p) != k::E_PAREN {
                break;
            }
            n = p;
        }
        if let Some(t) = self.site_tok {
            self.cx.site_byte(t)
        } else if n != NONE && (n as usize) < body.len() {
            match body.tok.get(n as usize).copied() {
                Some(t) if t != NONE && t != 0 => self.cx.site_byte(t),
                _ => body.span[n as usize][0],
            }
        } else {
            NONE
        }
    }

    /// Emits a `&'static Location` slot for `(caller_loc, site_byte)` (`caller_loc` when present, else `site_byte`).
    pub fn location_slot_for(&mut self, caller_loc: Option<Slot>, site_byte: u32) -> R<Slot> {
        if let Some(s) = caller_loc {
            return Ok(s);
        }
        let at = self.cx.line_col(site_byte);
        let off = self.cx.location_data(self.b.m, at)?;
        let p = self.tmp(TY_PTR);
        self.b.global_addr(p, false, off);
        Ok(p)
    }

    /// The `&'static Location` to pass for the current site: the incoming one inside a `#[track_caller]` fn, else
    /// a constant for `self.site`.
    pub fn caller_arg(&mut self) -> R<Slot> {
        if let Some(s) = self.caller_loc {
            return Ok(s);
        }
        let byte = self.current_site_byte();
        self.location_slot_for(None, byte)
    }
}
