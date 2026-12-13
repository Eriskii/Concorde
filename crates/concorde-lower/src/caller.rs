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
use concorde_check::ast::NONE;
use concorde_codegen::ir::{ModuleBuf, RelocTarget, Slot};
use concorde_codegen::opcodes::*;
use concorde_layout::data::FieldsShape;
use concorde_resolve::consts::dk;
use concorde_ty::consts::tk;
use std::rc::Rc;

/// Where std's sources are (the loader's paths) and what rustc prints for them.
const RUST_SRC: &str = env!("CONCORDE_RUST_SRC");
const RUSTC_COMMIT: &str = env!("CONCORDE_RUSTC_COMMIT");

/// Pushes `at + i` for every newline `s[i]`, eight bytes at a time (a file is scanned once per lowering context, and
/// the shards scan megabytes).
fn newlines(s: &[u8], at: u32, out: &mut Vec<u32>) {
    const ONES: u64 = 0x0101_0101_0101_0101;
    const HIGH: u64 = 0x8080_8080_8080_8080;
    let (chunks, tail) = s.as_chunks::<8>();
    let mut i = 0u32;
    for c in chunks {
        let x = u64::from_le_bytes(*c) ^ (ONES * b'\n' as u64);
        // A byte of `x` is zero exactly where `c` has a newline; this marks the high bit of exactly those bytes.
        let mut z = !(((x & !HIGH) + !HIGH) | x) & HIGH;
        while z != 0 {
            out.push(at + i + z.trailing_zeros() / 8);
            z &= z - 1;
        }
        i += 8;
    }
    for (k, &b) in tail.iter().enumerate() {
        if b == b'\n' {
            out.push(at + i + k as u32);
        }
    }
}

impl Cx<'_> {
    /// Whether instances of `def` take the hidden caller location: the attribute on the fn, or (inherited, as in
    /// rustc) on the trait method an impl method implements (`SliceIndex::index`).
    pub fn track_caller(&mut self, def: u32) -> bool {
        if let Some(&b) = self.tc.get(&def) {
            return b;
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
        self.tc.insert(def, b);
        b
    }

    /// `&'static core::panic::Location<'static>`.
    pub fn loc_ref_ty(&mut self) -> R<u32> {
        let d = self.f.def("core::panic::location::Location").ok_or("no core::panic::location::Location")?;
        let t = self.tcx().adt(d, &[]);
        Ok(self.tcx().mk(tk::REF, t, 0))
    }

    /// The byte offset a location for token `tok` names: the first token of the outermost macro call whose expansion
    /// made it (tokens a macro copied from its arguments keep their own place).
    pub fn site_byte(&self, tok: u32) -> u32 {
        let ex = self.prov.ex;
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
        ex.toks.lo.get(tok as usize).copied().unwrap_or(NONE)
    }

    /// `(file as rustc prints it, line, column)` of a byte offset: 1-based line, column in chars plus one.
    pub fn line_col(&mut self, byte: u32) -> Option<(String, u32, u32)> {
        let parsed = &self.prov.refs.corpus.parsed;
        let base = &self.prov.ex.src.base;
        let nf = parsed.paths.len().min(parsed.file_start.len());
        let f = parsed.file_start[..nf].partition_point(|&s| s <= byte).checked_sub(1)?;
        let lo = parsed.file_start[f] as usize;
        let hi = parsed.file_start.get(f + 1).map_or(base.len(), |&h| h as usize).min(base.len());
        if byte as usize >= hi {
            return None;
        }
        let lines = match self.line_starts.get(&(f as u32)) {
            Some(l) => l.clone(),
            None => {
                let mut v = vec![lo as u32];
                newlines(&base[lo..hi], lo as u32 + 1, &mut v);
                let v = Rc::new(v);
                self.line_starts.insert(f as u32, v.clone());
                v
            }
        };
        let li = lines.partition_point(|&s| s <= byte) - 1;
        let start = lines[li] as usize;
        let col = std::str::from_utf8(&base[start..byte as usize]).map_or(byte as usize - start, |s| s.chars().count());
        Some((self.display_path(f), li as u32 + 1, col as u32 + 1))
    }

    /// The path rustc puts in a `Location`: std's sources remapped to `/rustc/<commit>/`, the root file of the user
    /// crate or of a library compiled with it as it was named on its command line (that name's directory for the other
    /// files of the crate: the crate whose root's directory is the longest prefix of the path names it, as the
    /// expander's `display_path` for `file!`).
    fn display_path(&self, f: usize) -> String {
        let p = self.prov.refs.corpus.parsed.paths[f].to_string_lossy().to_string();
        if let Some(rest) = p.strip_prefix(RUST_SRC) {
            return format!("/rustc/{RUSTC_COMMIT}/{rest}");
        }
        let files = std::iter::once(self.user_file.as_str()).chain(self.libs.iter().map(|l| l.file.as_str()));
        let mut best: Option<(usize, String)> = None;
        for file in files {
            let given = std::path::Path::new(file);
            let Ok(root) = std::fs::canonicalize(given) else { continue };
            if root.to_string_lossy() == p {
                return file.to_string();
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

    /// The data offset of a `Location` constant (deduplicated); its `filename` is NUL-terminated in rodata.
    pub fn location_data(&mut self, m: &mut ModuleBuf, file: &str, line: u32, col: u32) -> R<u32> {
        let key = (file.to_string(), line, col);
        if let Some(&o) = self.locs.get(&key) {
            return Ok(o);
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
        self.log_item(off, bytes.len(), 8, crate::merge::ik::CONTENT, 0);
        m.add_reloc(off + fo as u32, RelocTarget::Rodata(s), 0);
        self.locs.insert(key, off);
        Ok(off)
    }
}

impl Fx<'_, '_, '_> {
    /// The `&'static Location` to pass for the current site: the incoming one inside a `#[track_caller]` fn, else
    /// a constant for `self.site`.
    pub fn caller_arg(&mut self) -> R<Slot> {
        if let Some(s) = self.caller_loc {
            return Ok(s);
        }
        let n = self.site;
        let body = &self.tb.body;
        let byte = if let Some(t) = self.site_tok {
            self.cx.site_byte(t)
        } else if n != NONE && (n as usize) < body.len() {
            match body.tok.get(n as usize).copied() {
                Some(t) if t != NONE && t != 0 => self.cx.site_byte(t),
                _ => body.span[n as usize][0],
            }
        } else {
            NONE
        };
        let (file, line, col) = self.cx.line_col(byte).unwrap_or_else(|| ("<unknown>".to_string(), 0, 0));
        let off = self.cx.location_data(self.b.m, &file, line, col)?;
        let p = self.tmp(TY_PTR);
        self.b.global_addr(p, false, off);
        Ok(p)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn newlines_equal_a_byte_scan() {
        // Every byte value around newlines, every alignment of the input and of its tail.
        let mut s: Vec<u8> = (0..=255u8).collect();
        s.extend(b"\n\n\x0a\x8a\x0b\x09\n");
        for k in 0..300 {
            s.push(if k % 7 == 0 { b'\n' } else { (k * 37 % 251) as u8 });
        }
        for lo in 0..16 {
            for hi in s.len() - 16..=s.len() {
                let t = &s[lo..hi];
                let mut fast = vec![];
                super::newlines(t, 5, &mut fast);
                let slow: Vec<u32> =
                    t.iter().enumerate().filter(|(_, b)| **b == b'\n').map(|(i, _)| 5 + i as u32).collect();
                assert_eq!(fast, slow, "lo {lo} hi {hi}");
            }
        }
    }
}
